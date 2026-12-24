#include "llama-adapter.h"
#include "models.h"
#include "pi-model.h"
#include "pi0-perf.h"

#include <cstdlib>
#include <cstring>

llm_build_pi0_ae::llm_build_pi0_ae(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const int64_t n_inference_steps = hparams.inference_steps;
    const int64_t action_steps = hparams.action_steps;
    const int64_t ae_hidden_dim = hparams.n_embd_ae;
    GGML_UNUSED(ae_hidden_dim);

    // Legacy Jetson-PI AE path for PI_MODEL=pi0
    if (pi_model_kind_is_pi0(pi_model_kind_from_env())) {
        const int32_t n_unroll = cross && cross->pi0_decode_unroll >= 2
            ? cross->pi0_decode_unroll
            : 1;
        ggml_tensor * cur;
        ggml_tensor * inpL;

        auto cross_kv_tensors = build_inp_cross_kv_pi0();
        ggml_tensor * inp_pos_ae = build_inp_pos_ae(action_steps);
        auto * inp_attn_ae = build_attn_inp_no_cache_ae(action_steps+1,cross_kv_tensors[0]->ne[2]+action_steps+1);

        ggml_tensor * state = build_inp_state();
        ggml_tensor * actions = build_inp_action();
        ggml_cont(ctx0, actions);
        cb(state, "state_in", -1);
        cb(actions, "action_in", -1);
        
        
        
        state = build_lora_mm(model.state_proj, state);
        state = ggml_add(ctx0, state, model.state_proj_b);
        ggml_tensor * last_state = nullptr;
        for (int32_t step = 0; step < n_unroll; ++step) {
            ggml_tensor * time_expanded = build_inp_sinusoidal_embedding(step);
            cur = build_lora_mm(model.action_in, actions);
            cur = ggml_add(ctx0, cur, model.action_in_b);
            cur = ggml_concat(ctx0, cur, time_expanded, 0);
            cur = build_lora_mm(model.action_time_in, cur);
            cur = ggml_add(ctx0, cur, model.action_time_in_b);
            cur = ggml_silu(ctx0, cur);
            cur = build_lora_mm(model.action_time_out, cur);
            cur = ggml_add(ctx0, cur, model.action_time_out_b);
            cur = ggml_concat(ctx0, state, cur, 1);

            
            inpL=cur;
            {
                for (int il = n_layer/2; il < n_layer; ++il) {
                    cur = build_norm_pi0(inpL,
                        model.layers[il].attn_norm, NULL,
                        LLM_NORM_RMS, il);
                    
                    // self-attention
                    {
                        // compute Q and K and RoPE them
                        ggml_tensor * Qcur = build_lora_mm(model.layers[il].wq, cur);
                        ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur);
                        ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur);
                        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    action_steps+1);
                        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, action_steps+1);
                        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, action_steps+1);

                        Qcur = ggml_rope_ext(
                                ctx0, Qcur, inp_pos_ae, nullptr,
                                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                                ext_factor, attn_factor, beta_fast, beta_slow);
                        Kcur = ggml_rope_ext(
                                ctx0, Kcur, inp_pos_ae, nullptr,
                                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                                ext_factor, attn_factor, beta_fast, beta_slow);
                        
                        ggml_tensor * Kcur_old = cross_kv_tensors[2*(il-n_layer/2)];
                        ggml_tensor * Vcur_old = cross_kv_tensors[2*(il-n_layer/2)+1];

                        Kcur = ggml_concat(ctx0, Kcur_old, Kcur, 2);
                        Vcur = ggml_concat(ctx0, Vcur_old, Vcur, 2);

                        Qcur = ggml_scale(ctx0, Qcur, 1.0f / sqrtf(float(n_embd_head)));

                        
                        cur = build_attn(inp_attn_ae,
                                model.layers[il].wo, NULL, nullptr,
                                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f, il);

                    }
                    ggml_tensor * sa_out = ggml_add(ctx0, cur, inpL);

                    cur = build_norm_pi0(sa_out,
                            model.layers[il].ffn_norm, NULL,
                            LLM_NORM_RMS, il);
                    {
                        cur = build_ffn(cur,
                                model.layers[il].ffn_up,   NULL, NULL,
                                model.layers[il].ffn_gate, NULL, NULL,
                                model.layers[il].ffn_down, NULL, NULL,
                                NULL,
                                LLM_FFN_GELU, LLM_FFN_PAR, il);

                    }
                    cur = ggml_add(ctx0, cur, sa_out);
                    cur = build_cvec(cur, il);
                    inpL = cur;

                }




                cur = build_norm_pi0(cur,
                    model.ae_output_norm, NULL,
                    LLM_NORM_RMS, -1);
                ggml_tensor * action_out = (model.action_out->type == GGML_TYPE_F16)
                    ? ggml_cast(ctx0, model.action_out, GGML_TYPE_F32)
                    : model.action_out;
                cur = build_lora_mm(action_out, cur);
                if (model.action_out_b) {
                    ggml_tensor * action_out_b = (model.action_out_b->type == GGML_TYPE_F16)
                    ? ggml_cast(ctx0, model.action_out_b, GGML_TYPE_F32)
                    : model.action_out_b;
                    cur = ggml_add(ctx0, cur, action_out_b);
                }
                cur = ggml_scale(ctx0, cur, 1.0f / n_inference_steps);
            }

            if (n_unroll >= 2) {
                last_state = ggml_view_2d(ctx0, cur, hparams.action_dim, 1, cur->nb[1], 0);
                ggml_tensor * action_velocity = ggml_view_2d(
                    ctx0, cur, hparams.action_dim, action_steps, cur->nb[1], cur->nb[1]);
                actions = ggml_sub(ctx0, actions, action_velocity);
            }
        }

        res->action = n_unroll >= 2
            ? ggml_cont(ctx0, ggml_concat(ctx0, last_state, actions, 1))
            : cur;
        ggml_build_forward_expand(gf, res->action);
        
        
        return;
    }

    ggml_tensor * cur;
    ggml_tensor * inpL;

    auto cross_kv_tensors = build_inp_cross_kv_pi0();
    const bool weights_are_pi05 = model.time_mlp_in != nullptr &&
                                  model.time_mlp_out != nullptr &&
                                  model.ae_output_norm_dense != nullptr;
    const pi_model_kind pi_model = pi_model_kind_from_env();
    const bool is_pi05 = weights_are_pi05 && !pi_model_kind_is_pi0(pi_model);

    const char * pi05_debug_env = std::getenv("PI05_DEBUG_PREFIX");
    const bool keep_debug = is_pi05 && pi05_debug_env != nullptr && pi05_debug_env[0] != '\0' && std::strcmp(pi05_debug_env, "0") != 0;

    auto mark_debug = [&](ggml_tensor * t, const char * name, int il) {
        if (keep_debug && t != nullptr) {
            ggml_set_name(t, name);
            ggml_set_output(t);
        }
        cb(t, name, il);
    };

    auto mark_debug_window = [&](ggml_tensor * t, const char * name, int64_t offset, int64_t len, int il) {
        if (!keep_debug || t == nullptr || t->type != GGML_TYPE_F32 || offset < 0 || len <= 0 || offset + len > t->ne[0]) {
            return;
        }
        ggml_tensor * w = ggml_view_1d(ctx0, t, len, offset * ggml_element_size(t));
        mark_debug(w, name, il);
        ggml_build_forward_expand(gf, w);
    };

    // extend the existing prefix shared-cast switch to AE.
    // This shares a conversion within a step, never an activation across steps.
    const char * shared_cast_env = std::getenv("PI05_FP16_SHARED_CAST");
    const bool   share_fp16      = is_pi05 && !keep_debug && shared_cast_env && std::atoi(shared_cast_env) != 0;

    const auto enabled = [&](const char * name) {
        const char * v = std::getenv(name);
        return is_pi05 && !keep_debug && v && std::atoi(v) != 0;
    };
    const bool fuse_norm      = enabled("PI05_FUSE_NORM");
    const bool fuse_residual  = enabled("PI05_FUSE_RESIDUAL");
    const bool fuse_geglu     = enabled("PI05_FUSE_GEGLU");
    const bool flat_attention = enabled("EAGLE_AE_FLAT_ATTN") && n_head_kv == 1;
    auto       fusion_node    = [&](const char * name, ggml_type type, int64_t width, int64_t rows,
                           std::initializer_list<ggml_tensor *> args) {
        std::vector<ggml_tensor *> inputs(args);
        auto                       cpu_abort = [](ggml_tensor *, int, int, void *) {
            GGML_ABORT("PI0.5 fused kernel requires CANN");
        };
        auto * t = ggml_custom_4d(ctx0, type, width, rows, 1, 1, inputs.data(), inputs.size(), cpu_abort, 1, nullptr);
        ggml_set_name(t, name);
        return t;
    };

    auto pi05_dense = [&](ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) -> ggml_tensor * {
        ggml_tensor * out = build_lora_mm(w, x);
        if (b != nullptr) {
            out = ggml_add(ctx0, out, b);
        }
        return out;
    };

    ggml_tensor * state = is_pi05 ? nullptr : build_inp_state();
    ggml_tensor * actions = build_inp_action();
    std::vector<ggml_tensor *> persistent_action_nodes;
    if (is_pi05) {
        if (keep_debug) {
            mark_debug(actions, "action_in", -1);
        }
    } else {
        ggml_cont(ctx0, actions);
        cb(state, "state_in", -1);
        cb(actions, "action_in", -1);
    }

    const int64_t suffix_len = is_pi05 ? action_steps : (action_steps + 1);

    ggml_tensor * inp_pos_ae = build_inp_pos_ae(suffix_len - 1);
    ggml_tensor * rope_ff = is_pi05 ? build_inp_rope_freq_factors_pi0() : nullptr;
    auto *        inp_attn_ae =
        flat_attention ? nullptr : build_attn_inp_no_cache_ae(suffix_len, cross_kv_tensors[0]->ne[2] + suffix_len);

    int modulation_step = 0;
    auto build_pi05_modulation = [&](ggml_tensor * cond, ggml_tensor * dense_w, ggml_tensor * dense_b, int il, const char * tag) -> std::array<ggml_tensor *, 3> {
        GGML_ASSERT(cond != nullptr);
        GGML_ASSERT(dense_w != nullptr);

        ggml_tensor * modulation;
        if (cross && cross->pi05_modulation_gpu && !keep_debug) {
            auto table = cross->pi05_modulation_gpu;
            const int slot = il < 0 ? int(table->ne[1]) - 1 :
                2 * (il - n_layer / 2) + (std::strcmp(tag, "pi05_ffn_mod") == 0);
            GGML_ASSERT(modulation_step >= 0 && modulation_step < table->ne[2]);
            modulation = ggml_view_2d(ctx0, table, table->ne[0], 1, table->nb[1],
                modulation_step * table->nb[2] + slot * table->nb[1]);
            set_tensor_backend_from_buffer(modulation, table);
        } else {
            modulation = pi05_dense(dense_w, dense_b, cond);
        }

        const int64_t dim = modulation->ne[0] / 3;
        GGML_ASSERT(modulation->ne[0] == 3 * dim);

        ggml_tensor * scale = ggml_view_2d(ctx0, modulation, dim, modulation->ne[1], modulation->nb[1], 0 * dim * modulation->nb[0]);
        ggml_tensor * shift = ggml_view_2d(ctx0, modulation, dim, modulation->ne[1], modulation->nb[1], 1 * dim * modulation->nb[0]);
        ggml_tensor * gate  = ggml_view_2d(ctx0, modulation, dim, modulation->ne[1], modulation->nb[1], 2 * dim * modulation->nb[0]);

        GGML_UNUSED(tag);
        GGML_UNUSED(il);
        return { scale, shift, gate };
    };

    auto build_pi05_norm = [&](ggml_tensor * x, ggml_tensor * norm_w, ggml_tensor * dense_w, ggml_tensor * dense_b, ggml_tensor * cond, int il, const char * tag) -> std::pair<ggml_tensor *, ggml_tensor *> {
        auto mod = build_pi05_modulation(cond, dense_w, dense_b, il, tag);
        if (fuse_norm) {
            GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == 1024 && x->ne[1] == 10);
            // Only the layer norms feeding known F16 QKV/FFN weights qualify.
            // Keep final action normalization and all debug paths unchanged.
            const bool norm_half =
                enabled("EAGLE_NORM_F16") && il >= 0 && fuse_residual && model.layers[il].wq->type == GGML_TYPE_F16 &&
                model.layers[il].wk->type == GGML_TYPE_F16 && model.layers[il].wv->type == GGML_TYPE_F16 &&
                model.layers[il].ffn_up->type == GGML_TYPE_F16 && model.layers[il].ffn_gate->type == GGML_TYPE_F16;
            auto * result = fusion_node(norm_half ? "pi05k_norm_f16" : "pi05f_norm",
                                        norm_half ? GGML_TYPE_F16 : GGML_TYPE_F32, 1024, 10, { x, mod[0], mod[1] });
            memcpy(reinterpret_cast<char *>(result->op_params) + 32, &hparams.f_norm_rms_eps, sizeof(float));
            auto * gate = mod[2];
            if (!fuse_residual && gate->ne[1] != 10) {
                gate = ggml_repeat(ctx0, gate, result);
            }
            return { result, gate };
        }
        ggml_tensor * normed = is_pi05
            ? build_norm_pi0(x, nullptr, nullptr, LLM_NORM_RMS, il)
            : build_norm_pi0(x, norm_w, nullptr, LLM_NORM_RMS, il);

        ggml_tensor * scale = mod[0];
        ggml_tensor * shift = mod[1];
        ggml_tensor * gate  = mod[2];
        if (scale->ne[1] != normed->ne[1]) {
            scale = ggml_repeat(ctx0, scale, normed);
            shift = ggml_repeat(ctx0, shift, normed);
            if (!fuse_residual) {
                gate = ggml_repeat(ctx0, gate, normed);
            }
        }

        ggml_tensor * scaled_normed = ggml_mul(ctx0, normed, scale);
        normed = ggml_add(ctx0, normed, scaled_normed);
        normed = ggml_add(ctx0, normed, shift);
        return { normed, gate };
    };

    auto build_pi05_gated_residual = [&](ggml_tensor * residual, ggml_tensor * branch, ggml_tensor * gate, int il,
                                         const char * tag) -> ggml_tensor * {
        if (fuse_residual) {
            GGML_ASSERT(residual->ne[0] == 1024 && residual->ne[1] == 10 && gate->ne[1] == 1);
            return fusion_node("pi05f_residual", GGML_TYPE_F32, 1024, 10, { residual, branch, gate });
        }
        ggml_tensor * gated = ggml_mul(ctx0, branch, gate);
        ggml_tensor * out = ggml_add(ctx0, residual, gated);
        GGML_UNUSED(tag);
        GGML_UNUSED(il);
        return out;
    };

    auto pi05_adarms_from_sinusoid = [&](ggml_tensor * time_expanded) -> ggml_tensor * {
        ggml_tensor * time_cond = ggml_view_2d(ctx0, time_expanded, hparams.n_embd_ae, 1, time_expanded->nb[1], 0);
        ggml_tensor * adarms_cond_raw = build_lora_mm(model.time_mlp_in, time_cond);
        adarms_cond_raw = ggml_add(ctx0, adarms_cond_raw, model.time_mlp_in_b);
        adarms_cond_raw = ggml_silu(ctx0, adarms_cond_raw);
        adarms_cond_raw = build_lora_mm(model.time_mlp_out, adarms_cond_raw);
        adarms_cond_raw = ggml_add(ctx0, adarms_cond_raw, model.time_mlp_out_b);
        adarms_cond_raw = ggml_silu(ctx0, adarms_cond_raw);
        return adarms_cond_raw;
    };

    // One layer-owned buffer, initialized from this request's prefix once.
    // Subsequent denoise steps update only the dynamic 10-token suffix.
    const char * kv_buffer_env  = std::getenv("EAGLE_AE_KV_BUFFER");
    const int    kv_buffer_mode = flat_attention && kv_buffer_env ? std::atoi(kv_buffer_env) : 0;
    GGML_ASSERT(kv_buffer_mode >= 0 && kv_buffer_mode <= 1);
    std::vector<ggml_tensor *> prepared_kv(n_layer / 2, nullptr);
    int ae_call_count = 0;

    auto run_ae_stack = [&](ggml_tensor * actions_in, ggml_tensor * adarms_cond_in) -> ggml_tensor * {
        bool dbg_this = keep_debug && (ae_call_count == 0);
        ae_call_count++;
        modulation_step = (cross ? cross->pi0_decode_step : 0) + ae_call_count - 1;

        if (dbg_this) {
            mark_debug(actions_in, "pi05_dbg_ae_input", -1);
            mark_debug(adarms_cond_in, "pi05_dbg_ae_adarms", -1);
        }

        ggml_tensor * cur_local = build_lora_mm(model.action_in, actions_in);
        cur_local = ggml_add(ctx0, cur_local, model.action_in_b);

        if (dbg_this) {
            mark_debug(cur_local, "pi05_dbg_ae_input_proj", -1);
        }

        ggml_tensor * inpL_local = cur_local;
        for (int il = n_layer / 2; il < n_layer; ++il) {
            bool dbg_layer_detail = dbg_this && (il == n_layer / 2);  // Q/K/V/RoPE for layer 0 only
            bool dbg_layer_summary = dbg_this;  // attn_out/ffn_out/out for ALL layers
            int dbg_li = il - n_layer / 2;
            ggml_tensor * attn_gate = nullptr;
            if (is_pi05) {
                auto norm_and_gate = build_pi05_norm(
                    inpL_local,
                    model.layers[il].attn_norm,
                    model.layers[il].attn_norm_dense,
                    model.layers[il].attn_norm_dense_b,
                    adarms_cond_in,
                    il,
                    "pi05_attn_mod");
                cur_local = norm_and_gate.first;
                attn_gate = norm_and_gate.second;
                if (dbg_layer_detail) {
                    mark_debug(ggml_cont(ctx0, cur_local), "pi05_dbg_ae_l0_attn_norm", il);
                    mark_debug(ggml_cont(ctx0, attn_gate), "pi05_dbg_ae_l0_attn_gate", il);
                }
            } else {
                cur_local = build_norm_pi0(inpL_local,
                    model.layers[il].attn_norm, NULL,
                    LLM_NORM_RMS, il);
            }

            {
                ggml_tensor * qkv_in = cur_local;
                if (share_fp16 && cur_local->type == GGML_TYPE_F32 && model.layers[il].wq->type == GGML_TYPE_F16 &&
                    model.layers[il].wk->type == GGML_TYPE_F16 && model.layers[il].wv->type == GGML_TYPE_F16) {
                    qkv_in = ggml_cast(ctx0, cur_local, GGML_TYPE_F16);
                    ggml_format_name(qkv_in, "pi05_ae_shared_qkv_f16_l%d_s%d", il, modulation_step);
                }
                ggml_tensor *Qcur, *Kcur, *Vcur;
                auto *       wq             = model.layers[il].wq;
                auto *       wk             = model.layers[il].wk;
                auto *       wv             = model.layers[il].wv;
                const char * rope_cache_env = std::getenv("GGML_CANN_AE_ROPE_CACHE");
                const bool   attention_ready =
                    enabled("EAGLE_ATTENTION_READY") && kv_buffer_mode == 1 && flat_attention && suffix_len == 10 &&
                    n_embd_head == 256 && n_head == 8 && n_head_kv == 1 && n_rot == 256 &&
                    rope_type == GGML_ROPE_TYPE_NEOX && loras->empty() && qkv_in->type == GGML_TYPE_F16 &&
                    ggml_is_contiguous(qkv_in) && qkv_in->ne[0] == 1024 && wq->type == GGML_TYPE_F16 &&
                    wk->type == GGML_TYPE_F16 && wv->type == GGML_TYPE_F16 && wq->ne[0] == 1024 && wk->ne[0] == 1024 &&
                    wv->ne[0] == 1024 && wq->ne[1] == 2048 && wk->ne[1] == 256 && wv->ne[1] == 256 && rope_ff &&
                    rope_cache_env && std::strcmp(rope_cache_env, "on") == 0;
                if (attention_ready) {
                    Qcur = fusion_node("pi05f_mm_f16_q", GGML_TYPE_F16, 2048, 10, { wq, qkv_in });
                    Kcur = fusion_node("pi05f_mm_f16_k", GGML_TYPE_F16, 256, 10, { wk, qkv_in });
                    Vcur = fusion_node("pi05f_mm_f16_v", GGML_TYPE_F16, 256, 10, { wv, qkv_in });
                } else {
                    Qcur = is_pi05 ? pi05_dense(wq, nullptr, qkv_in) : build_lora_mm(wq, qkv_in);
                    Kcur = is_pi05 ? pi05_dense(wk, nullptr, qkv_in) : build_lora_mm(wk, qkv_in);
                    Vcur = is_pi05 ? pi05_dense(wv, nullptr, qkv_in) : build_lora_mm(wv, qkv_in);
                }

                if (dbg_layer_detail) {
                    mark_debug(Qcur, "pi05_dbg_ae_l0_q_pre", il);
                    mark_debug(Kcur, "pi05_dbg_ae_l0_k_pre", il);
                    mark_debug(Vcur, "pi05_dbg_ae_l0_v", il);
                }

                Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    suffix_len);
                Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, suffix_len);
                Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, suffix_len);

                if (dbg_layer_detail) {
                    mark_debug_window(Qcur, "pi05_dbg_ae_l0_q_pre_rope_d128_135", 128, 8, il);
                    mark_debug_window(Kcur, "pi05_dbg_ae_l0_k_pre_rope_d128_135", 128, 8, il);
                }

                // Keep canonical RoPE metadata in this GGML context. In the
                // fused path this descriptor is NOT an executable graph node;
                // positions/factors remain explicit custom-node dependencies.
                auto * rope_descriptor =
                    ggml_rope_ext(ctx0, Qcur, inp_pos_ae, rope_ff, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                                  ext_factor, attn_factor, beta_fast, beta_slow);
                if (!attention_ready) {
                    Qcur = rope_descriptor;
                    Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos_ae, rope_ff, n_rot, rope_type, n_ctx_orig, freq_base,
                                         freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                }

                if (dbg_layer_detail) {
                    mark_debug(Qcur, "pi05_dbg_ae_l0_q_post", il);
                    mark_debug(Kcur, "pi05_dbg_ae_l0_k_post", il);
                    mark_debug_window(Qcur, "pi05_dbg_ae_l0_q_post_d128", 128, 8, il);
                    mark_debug_window(Kcur, "pi05_dbg_ae_l0_k_post_d128", 128, 8, il);
                }

                ggml_tensor * Kcur_old = cross_kv_tensors[2 * (il - n_layer / 2)];
                ggml_tensor * Vcur_old = cross_kv_tensors[2 * (il - n_layer / 2) + 1];

                ggml_tensor * packed_kv = nullptr;
                if (kv_buffer_mode) {
                    GGML_ASSERT(n_embd_head == 256 && suffix_len == 10 && n_head_kv == 1);
                    const int     layer  = il - n_layer / 2;
                    const int64_t prefix = Kcur_old->ne[2];
                    if (!prepared_kv[layer]) {
                        auto * kp = ggml_reshape_2d(ctx0, Kcur_old, 256, prefix);
                        auto * vp = ggml_reshape_2d(ctx0, Vcur_old, 256, prefix);
                        kp = ggml_pad(ctx0, kp, 0, suffix_len, 0, 0);
                        vp          = ggml_pad(ctx0, vp, 0, suffix_len, 0, 0);
                        auto * pair = ggml_concat(ctx0, ggml_reshape_1d(ctx0, kp, ggml_nelements(kp)),
                                                  ggml_reshape_1d(ctx0, vp, ggml_nelements(vp)), 0);
                        if (attention_ready) {
                            pair = ggml_pad(ctx0, pair, 20480, 0, 0, 0);
                        }
                        ggml_set_name(pair, "pi05k_prefix_kv_prepare");
                        prepared_kv[layer] = pair;
                    }
                    ggml_tensor * args[]    = { Kcur, Vcur };
                    auto          cpu_abort = [](ggml_tensor *, int, int, void *) {
                        GGML_ABORT("KV suffix update requires CANN");
                    };
                    if (attention_ready) {
                        ggml_tensor * ready_args[] = { Qcur, Kcur, Vcur, inp_pos_ae, rope_ff };
                        packed_kv =
                            ggml_custom_inplace(ctx0, prepared_kv[layer], ready_args, 5, cpu_abort, 1, rope_descriptor);
                        ggml_set_name(packed_kv, "pi05k_attention_ready");
                        Qcur = ggml_view_3d(ctx0, packed_kv, 256, 8, 10, 256 * sizeof(float), 2048 * sizeof(float),
                                            2 * (prefix + 10) * 256 * sizeof(float));
                    } else {
                        packed_kv = ggml_custom_inplace(ctx0, prepared_kv[layer], args, 2, cpu_abort, 1, nullptr);
                        ggml_set_name(packed_kv, "pi05k_kv_append");
                    }
                    prepared_kv[layer] = packed_kv;
                } else {
                    Kcur = ggml_concat(ctx0, Kcur_old, Kcur, 2);
                    Vcur = ggml_concat(ctx0, Vcur_old, Vcur, 2);
                }

                if (!attention_ready) {
                    Qcur = ggml_scale(ctx0, Qcur, 1.0f / sqrtf(float(n_embd_head)));
                }

                if (flat_attention) {
                    // pi0.5 AE has one KV head and all valid action queries
                    // attend to all prefix/action positions (zero additive mask).
                    // Keep [token, head] rows together rather than transposing
                    // to [head, token] and transposing back after attention.
                    GGML_ASSERT(is_pi05 && n_head_kv == 1 && ggml_is_contiguous(Qcur));
                    const int64_t kv_len = Kcur_old->ne[2] + suffix_len;
                    auto *        q2     = ggml_reshape_2d(ctx0, Qcur, n_embd_head, n_head * suffix_len);
                    ggml_tensor * k2;
                    if (!packed_kv) {
                        k2 = ggml_reshape_2d(ctx0, Kcur, n_embd_head, kv_len);
                    } else {
                        k2 = ggml_view_2d(ctx0, packed_kv, n_embd_head, kv_len, n_embd_head * sizeof(float), 0);
                    }
                    auto * scores = ggml_mul_mat(ctx0, k2, q2);
                    ggml_set_name(scores, "pi05k_ae_qk");
                    // Original mask rows 0..suffix_len-1 are all +0; padding
                    // rows are never evaluated. Preserve scale applied above.
                    auto * probs    = ggml_soft_max(ctx0, scores);
                    auto * v2       = packed_kv ?
                                          ggml_view_2d(ctx0, packed_kv, n_embd_head, kv_len, n_embd_head * sizeof(float),
                                                       kv_len * n_embd_head * sizeof(float)) :
                                          ggml_reshape_2d(ctx0, Vcur, n_embd_head, kv_len);
                    auto * attended = fusion_node("pi05k_ae_pv", GGML_TYPE_F32, n_embd_head, n_head * suffix_len,
                                                  { ggml_transpose(ctx0, v2), probs });
                    ggml_set_name(attended, "pi05k_ae_pv");
                    cur_local = ggml_reshape_2d(ctx0, attended, n_embd_head * n_head, suffix_len);
                } else {
                    cur_local = build_attn(inp_attn_ae, is_pi05 ? nullptr : model.layers[il].wo, NULL, nullptr, Qcur,
                                           Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f, il);
                }
                if (is_pi05) {
                    cur_local = pi05_dense(model.layers[il].wo, nullptr, cur_local);
                }
                if (dbg_layer_summary) {
                    cur_local = ggml_cont(ctx0, cur_local);
                    { char _dn[64]; snprintf(_dn, sizeof(_dn), "pi05_dbg_ae_l%d_attn_out", dbg_li); mark_debug(cur_local, _dn, il); }
                }
            }

            ggml_tensor * sa_out = is_pi05
                ? build_pi05_gated_residual(inpL_local, cur_local, attn_gate, il, "pi05_attn_gated")
                : ggml_add(ctx0, cur_local, inpL_local);

            if (dbg_layer_summary) {
                { char _dn[64]; snprintf(_dn, sizeof(_dn), "pi05_dbg_ae_l%d_attn_res", dbg_li); mark_debug(sa_out, _dn, il); }
            }

            ggml_tensor * ffn_gate = nullptr;
            if (is_pi05) {
                auto norm_and_gate = build_pi05_norm(
                    sa_out,
                    model.layers[il].ffn_norm,
                    model.layers[il].ffn_norm_dense,
                    model.layers[il].ffn_norm_dense_b,
                    adarms_cond_in,
                    il,
                    "pi05_ffn_mod");
                cur_local = norm_and_gate.first;
                ffn_gate = norm_and_gate.second;
                if (dbg_layer_detail) {
                    mark_debug(ggml_cont(ctx0, cur_local), "pi05_dbg_ae_l0_ffn_norm", il);
                }
            } else {
                cur_local = build_norm_pi0(sa_out,
                        model.layers[il].ffn_norm, NULL,
                        LLM_NORM_RMS, il);
            }

            {
                if (is_pi05) {
                    ggml_tensor * ffn_in = cur_local;
                    if (share_fp16 && cur_local->type == GGML_TYPE_F32 &&
                        model.layers[il].ffn_up->type == GGML_TYPE_F16 &&
                        model.layers[il].ffn_gate->type == GGML_TYPE_F16) {
                        ffn_in = ggml_cast(ctx0, cur_local, GGML_TYPE_F16);
                        ggml_format_name(ffn_in, "pi05_ae_shared_ffn_f16_l%d_s%d", il, modulation_step);
                    }
                    ggml_tensor * ffn_up;
                    ggml_tensor * ffn_gate_proj;
                    if (fuse_geglu) {
                        GGML_ASSERT(ffn_in->ne[0] == 1024 && ffn_in->ne[1] == 10);
                        GGML_ASSERT(model.layers[il].ffn_up->type == GGML_TYPE_F16 &&
                                    model.layers[il].ffn_gate->type == GGML_TYPE_F16);
                        ffn_up        = fusion_node("pi05f_mm_f16_up", GGML_TYPE_F16, 4096, 10,
                                                    { model.layers[il].ffn_up, ffn_in });
                        ffn_gate_proj = fusion_node("pi05f_mm_f16_gate", GGML_TYPE_F16, 4096, 10,
                                                    { model.layers[il].ffn_gate, ffn_in });
                        cur_local     = fusion_node("pi05f_geglu", GGML_TYPE_F16, 4096, 10, { ffn_gate_proj, ffn_up });
                        // Down projection still writes an FP16-rounded output before F32.
                        // A reshape view supplies the existing precision-preservation tag.
                        cur_local     = ggml_reshape_2d(ctx0, cur_local, 4096, 10);
                        ggml_set_name(cur_local, "pi05_ae_shared_pi05f_geglu");
                    } else {
                        ffn_up        = pi05_dense(model.layers[il].ffn_up, nullptr, ffn_in);
                        ffn_gate_proj = pi05_dense(model.layers[il].ffn_gate, nullptr, ffn_in);
                        cur_local     = ggml_geglu_split(ctx0, ffn_gate_proj, ffn_up);
                    }
                    ggml_build_forward_expand(gf, cur_local);
                    cur_local = pi05_dense(model.layers[il].ffn_down, nullptr, cur_local);
                } else {
                    cur_local = build_ffn(cur_local,
                            model.layers[il].ffn_up,   NULL, NULL,
                            model.layers[il].ffn_gate, NULL, NULL,
                            model.layers[il].ffn_down, NULL, NULL,
                            NULL,
                            LLM_FFN_GELU, LLM_FFN_PAR, il);
                }
                if (dbg_layer_summary) {
                    cur_local = ggml_cont(ctx0, cur_local);
                    { char _dn[64]; snprintf(_dn, sizeof(_dn), "pi05_dbg_ae_l%d_ffn_out", dbg_li); mark_debug(cur_local, _dn, il); }
                }
            }

            cur_local = is_pi05
                ? build_pi05_gated_residual(sa_out, cur_local, ffn_gate, il, "pi05_ffn_gated")
                : ggml_add(ctx0, cur_local, sa_out);
            cur_local = build_cvec(cur_local, il);

            if (dbg_layer_summary) {
                { char _dn[64]; snprintf(_dn, sizeof(_dn), "pi05_dbg_ae_l%d_out", dbg_li); mark_debug(cur_local, _dn, il); }
            }

            inpL_local = cur_local;
        }

        if (is_pi05) {
            auto norm_and_gate = build_pi05_norm(
                cur_local,
                model.ae_output_norm,
                model.ae_output_norm_dense,
                model.ae_output_norm_dense_b,
                adarms_cond_in,
                -1,
                "pi05_out_mod");
            cur_local = norm_and_gate.first;
        } else {
            cur_local = build_norm_pi0(cur_local,
                model.ae_output_norm, NULL,
                LLM_NORM_RMS, -1);
        }
        if (dbg_this) {
            mark_debug(cur_local, "pi05_dbg_ae_norm_out", -1);
        }
        cur_local = build_lora_mm(model.action_out, cur_local);
        if (model.action_out_b) {
            cur_local = ggml_add(ctx0, cur_local, model.action_out_b);
        }
        if (dbg_this) {
            mark_debug(cur_local, "pi05_dbg_action_out_proj", -1);
        }
        return ggml_cont(ctx0, cur_local);
    };

    const int n_unroll = (is_pi05 && cross && cross->pi0_decode_unroll >= 2)
        ? (int) cross->pi0_decode_unroll
        : 1;
    const float dt = -1.0f / (float) hparams.inference_steps;

    if (is_pi05) {
        if (n_unroll == 1) {
            ggml_tensor * time0 = build_inp_sinusoidal_embedding(0);
            if (keep_debug) {
                mark_debug(time0, "pi05_dbg_ae_time_sinusoid", -1);
            }
            ggml_tensor * adarms = pi05_adarms_from_sinusoid(time0);
            if (keep_debug) {
                mark_debug(adarms, "pi05_dbg_ae_adarms_from_sinusoid", -1);
            }
            ggml_tensor * velocity = run_ae_stack(actions, adarms);
            if (llama_pi0_persistent_decode_enabled()) {
                ggml_tensor * updated = ggml_add(ctx0, actions, ggml_scale(ctx0, velocity, dt));
                res->action = ggml_cpy(ctx0, updated, actions);
            } else {
                res->action = velocity;
            }
        } else {
            ggml_tensor * cur_actions = actions;
            for (int u = 0; u < n_unroll; ++u) {
                ggml_tensor * time_u = build_inp_sinusoidal_embedding(u);
                ggml_tensor * v_u    = run_ae_stack(cur_actions, pi05_adarms_from_sinusoid(time_u));
                ggml_tensor * updated = ggml_add(ctx0, cur_actions, ggml_scale(ctx0, v_u, dt));
                // Keep each Euler result as an internal CUDA graph value. An
                // in-place CPY to the external action tensor at every step
                // makes the generic scheduler alternate CPU/CUDA splits on
                // Thor, defeating whole-trajectory capture.
                if (llama_pi0_persistent_decode_enabled()) {
                    persistent_action_nodes.push_back(updated);
                }
                cur_actions = updated;
            }
            res->action = cur_actions;
            if (llama_pi0_persistent_decode_enabled() && !keep_debug) {
                ggml_set_name(res->action, "pi05_ae_trajectory");
            }
        }
    } else {
        ggml_tensor * time_expanded = build_inp_sinusoidal_embedding(0);
        state = build_lora_mm(model.state_proj, state);
        state = ggml_add(ctx0, state, model.state_proj_b);

        cur = build_lora_mm(model.action_in, actions);
        cur = ggml_add(ctx0, cur, model.action_in_b);
        cur = ggml_concat(ctx0, cur, time_expanded, 0);
        cur = build_lora_mm(model.action_time_in, cur);
        cur = ggml_add(ctx0, cur, model.action_time_in_b);
        cur = ggml_silu(ctx0, cur);
        cur = build_lora_mm(model.action_time_out, cur);
        cur = ggml_add(ctx0, cur, model.action_time_out_b);
        cur = ggml_concat(ctx0, state, cur, 1);

        inpL = cur;
        for (int il = n_layer / 2; il < n_layer; ++il) {
            cur = build_norm_pi0(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);

            ggml_tensor * Qcur = build_lora_mm(model.layers[il].wq, cur);
            ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur);
            ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur);
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    suffix_len);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, suffix_len);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, suffix_len);

            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos_ae, rope_ff,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos_ae, rope_ff,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);

            ggml_tensor * Kcur_old = cross_kv_tensors[2 * (il - n_layer / 2)];
            ggml_tensor * Vcur_old = cross_kv_tensors[2 * (il - n_layer / 2) + 1];
            Kcur = ggml_concat(ctx0, Kcur_old, Kcur, 2);
            Vcur = ggml_concat(ctx0, Vcur_old, Vcur, 2);
            Qcur = ggml_scale(ctx0, Qcur, 1.0f / sqrtf(float(n_embd_head)));

            cur = build_attn(inp_attn_ae, model.layers[il].wo, NULL, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f, il);

            ggml_tensor * sa_out = ggml_add(ctx0, cur, inpL);

            cur = build_norm_pi0(sa_out, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL, NULL,
                    model.layers[il].ffn_gate, NULL, NULL,
                    model.layers[il].ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_GELU, LLM_FFN_PAR, il);
            cur = ggml_add(ctx0, cur, sa_out);
            cur = build_cvec(cur, il);
            inpL = cur;
        }

        cur = build_norm_pi0(cur, model.ae_output_norm, NULL, LLM_NORM_RMS, -1);
        ggml_tensor * action_out = (model.action_out->type == GGML_TYPE_F16)
            ? ggml_cast(ctx0, model.action_out, GGML_TYPE_F32)
            : model.action_out;
        cur = build_lora_mm(action_out, cur);
        if (model.action_out_b) {
            ggml_tensor * action_out_b = (model.action_out_b->type == GGML_TYPE_F16)
                ? ggml_cast(ctx0, model.action_out_b, GGML_TYPE_F32)
                : model.action_out_b;
            cur = ggml_add(ctx0, cur, action_out_b);
        }
        cur = ggml_scale(ctx0, cur, 1.0f / n_inference_steps);
        res->action = cur;
    }

    ggml_build_forward_expand(gf, res->action);
    if (is_pi05 && llama_pi0_persistent_decode_enabled()) {
        set_tensor_backend_from_buffer(actions, actions);
        for (ggml_tensor * node : persistent_action_nodes) {
            set_tensor_backend_from_buffer(node, actions);
        }
        pin_persistent_pi_time_views();
    }
}
