#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "Tools/Code/LDPC/Update_rule/OMS/Update_rule_OMS.hpp"
#include "Tools/Code/LDPC/Update_rule/SPA/Update_rule_SPA.hpp"

struct Aff3ctLdpcContext {
    size_t n_vars;
    size_t n_checks;
    size_t n_edges;
    std::vector<uint32_t> chk_offsets;
    std::vector<uint32_t> chk_vars;
    std::vector<uint32_t> var_offsets;
    std::vector<uint32_t> var_edges;
    std::vector<float> post_f32;
    std::vector<float> chk_msg_f32;
    std::vector<float> var_msg_f32;
    std::vector<float> contrib_f32;
    std::vector<int16_t> post_i16;
    std::vector<int8_t> chk_msg_i8;
    std::vector<int8_t> contrib_i8;
    aff3ct::tools::Update_rule_SPA<float> spa_rule;

    Aff3ctLdpcContext(size_t vars,
                      size_t checks,
                      size_t edges,
                      const uint32_t* chk_off,
                      const uint32_t* chk_var,
                      const uint32_t* var_off,
                      const uint32_t* var_edge,
                      uint32_t max_deg)
      : n_vars(vars)
      , n_checks(checks)
      , n_edges(edges)
      , chk_offsets(chk_off, chk_off + checks + 1)
      , chk_vars(chk_var, chk_var + edges)
      , var_offsets(var_off, var_off + vars + 1)
      , var_edges(var_edge, var_edge + edges)
      , post_f32(vars, 0.0f)
      , chk_msg_f32(edges, 0.0f)
      , var_msg_f32(edges, 0.0f)
      , contrib_f32(max_deg, 0.0f)
      , post_i16(vars, 0)
      , chk_msg_i8(edges, 0)
      , contrib_i8(max_deg, 0)
      , spa_rule(static_cast<unsigned>(max_deg))
    {
    }
};

static inline bool
syndrome_satisfied_f32(const Aff3ctLdpcContext* ctx)
{
    for (size_t c = 0; c < ctx->n_checks; ++c) {
        uint8_t parity = 0;
        const uint32_t start = ctx->chk_offsets[c];
        const uint32_t end = ctx->chk_offsets[c + 1];
        for (uint32_t e = start; e < end; ++e) {
            parity ^= (ctx->post_f32[ctx->chk_vars[e]] < 0.0f) ? 1 : 0;
        }
        if (parity != 0) {
            return false;
        }
    }
    return true;
}

static inline bool
syndrome_satisfied_i16(const Aff3ctLdpcContext* ctx)
{
    for (size_t c = 0; c < ctx->n_checks; ++c) {
        uint8_t parity = 0;
        const uint32_t start = ctx->chk_offsets[c];
        const uint32_t end = ctx->chk_offsets[c + 1];
        for (uint32_t e = start; e < end; ++e) {
            parity ^= (ctx->post_i16[ctx->chk_vars[e]] < 0) ? 1 : 0;
        }
        if (parity != 0) {
            return false;
        }
    }
    return true;
}

extern "C" {

Aff3ctLdpcContext*
ldpc_aff3ct_ctx_new(size_t n_vars,
                    size_t n_checks,
                    size_t n_edges,
                    const uint32_t* chk_offsets,
                    const uint32_t* chk_vars,
                    const uint32_t* var_offsets,
                    const uint32_t* var_edges,
                    uint32_t max_deg)
{
    return new Aff3ctLdpcContext(
      n_vars, n_checks, n_edges, chk_offsets, chk_vars, var_offsets, var_edges, max_deg);
}

void
ldpc_aff3ct_ctx_free(Aff3ctLdpcContext* ctx)
{
    delete ctx;
}

uint32_t
ldpc_aff3ct_layered_oms_i8(Aff3ctLdpcContext* ctx,
                           const int8_t* ch_llr,
                           uint32_t max_ite,
                           int8_t offset,
                           bool early_exit,
                           uint8_t* out_hard)
{
    aff3ct::tools::Update_rule_OMS<int8_t> rule(offset);
    std::fill(ctx->chk_msg_i8.begin(), ctx->chk_msg_i8.end(), static_cast<int8_t>(0));
    for (size_t v = 0; v < ctx->n_vars; ++v) {
        ctx->post_i16[v] = static_cast<int16_t>(ch_llr[v]);
    }

    uint32_t iters_used = 0;
    if (!early_exit || !syndrome_satisfied_i16(ctx)) {
        rule.begin_decoding(static_cast<int>(max_ite));
        for (uint32_t ite = 0; ite < max_ite; ++ite) {
            rule.begin_ite(static_cast<int>(ite));
            for (size_t c = 0; c < ctx->n_checks; ++c) {
                const uint32_t start = ctx->chk_offsets[c];
                const uint32_t end = ctx->chk_offsets[c + 1];
                const int deg = static_cast<int>(end - start);

                rule.begin_chk_node_in(static_cast<int>(c), deg);
                for (int p = 0; p < deg; ++p) {
                    const uint32_t e = start + static_cast<uint32_t>(p);
                    const uint32_t var = ctx->chk_vars[e];
                    int32_t ext = static_cast<int32_t>(ctx->post_i16[var]) -
                                  static_cast<int32_t>(ctx->chk_msg_i8[e]);
                    if (ext > 127)
                        ext = 127;
                    if (ext < -127)
                        ext = -127;
                    const int8_t c_val = static_cast<int8_t>(ext);
                    ctx->contrib_i8[p] = c_val;
                    rule.compute_chk_node_in(p, c_val);
                }
                rule.end_chk_node_in();

                rule.begin_chk_node_out(static_cast<int>(c), deg);
                for (int p = 0; p < deg; ++p) {
                    const uint32_t e = start + static_cast<uint32_t>(p);
                    const uint32_t var = ctx->chk_vars[e];
                    const int8_t old_msg = ctx->chk_msg_i8[e];
                    const int8_t new_msg = rule.compute_chk_node_out(p, ctx->contrib_i8[p]);
                    ctx->chk_msg_i8[e] = new_msg;
                    int32_t updated = static_cast<int32_t>(ctx->post_i16[var]) -
                                      static_cast<int32_t>(old_msg) +
                                      static_cast<int32_t>(new_msg);
                    if (updated > std::numeric_limits<int16_t>::max())
                        updated = std::numeric_limits<int16_t>::max();
                    if (updated < -std::numeric_limits<int16_t>::max())
                        updated = -std::numeric_limits<int16_t>::max();
                    ctx->post_i16[var] = static_cast<int16_t>(updated);
                }
                rule.end_chk_node_out();
            }
            rule.end_ite();
            iters_used = ite + 1;
            if (early_exit && syndrome_satisfied_i16(ctx)) {
                break;
            }
        }
        rule.end_decoding();
    }

    for (size_t v = 0; v < ctx->n_vars; ++v) {
        out_hard[v] = (ctx->post_i16[v] < 0) ? 1 : 0;
    }
    return iters_used;
}

uint32_t
ldpc_aff3ct_layered_oms_f32(Aff3ctLdpcContext* ctx,
                            const float* ch_llr,
                            uint32_t max_ite,
                            float offset,
                            bool early_exit,
                            uint8_t* out_hard)
{
    aff3ct::tools::Update_rule_OMS<float> rule(offset);
    std::fill(ctx->chk_msg_f32.begin(), ctx->chk_msg_f32.end(), 0.0f);
    std::copy_n(ch_llr, ctx->n_vars, ctx->post_f32.begin());

    uint32_t iters_used = 0;
    if (!early_exit || !syndrome_satisfied_f32(ctx)) {
        rule.begin_decoding(static_cast<int>(max_ite));
        for (uint32_t ite = 0; ite < max_ite; ++ite) {
            rule.begin_ite(static_cast<int>(ite));
            for (size_t c = 0; c < ctx->n_checks; ++c) {
                const uint32_t start = ctx->chk_offsets[c];
                const uint32_t end = ctx->chk_offsets[c + 1];
                const int deg = static_cast<int>(end - start);

                rule.begin_chk_node_in(static_cast<int>(c), deg);
                for (int p = 0; p < deg; ++p) {
                    const uint32_t e = start + static_cast<uint32_t>(p);
                    const float c_val = ctx->post_f32[ctx->chk_vars[e]] - ctx->chk_msg_f32[e];
                    ctx->contrib_f32[p] = c_val;
                    rule.compute_chk_node_in(p, c_val);
                }
                rule.end_chk_node_in();

                rule.begin_chk_node_out(static_cast<int>(c), deg);
                for (int p = 0; p < deg; ++p) {
                    const uint32_t e = start + static_cast<uint32_t>(p);
                    const float new_msg = rule.compute_chk_node_out(p, ctx->contrib_f32[p]);
                    ctx->chk_msg_f32[e] = new_msg;
                    ctx->post_f32[ctx->chk_vars[e]] = ctx->contrib_f32[p] + new_msg;
                }
                rule.end_chk_node_out();
            }
            rule.end_ite();
            iters_used = ite + 1;
            if (early_exit && syndrome_satisfied_f32(ctx)) {
                break;
            }
        }
        rule.end_decoding();
    }

    for (size_t v = 0; v < ctx->n_vars; ++v) {
        out_hard[v] = (ctx->post_f32[v] < 0.0f) ? 1 : 0;
    }
    return iters_used;
}

uint32_t
ldpc_aff3ct_layered_spa_f32(Aff3ctLdpcContext* ctx,
                            const float* ch_llr,
                            uint32_t max_ite,
                            bool early_exit,
                            uint8_t* out_hard)
{
    auto& rule = ctx->spa_rule;
    std::fill(ctx->chk_msg_f32.begin(), ctx->chk_msg_f32.end(), 0.0f);
    std::copy_n(ch_llr, ctx->n_vars, ctx->post_f32.begin());

    uint32_t iters_used = 0;
    if (!early_exit || !syndrome_satisfied_f32(ctx)) {
        rule.begin_decoding(static_cast<int>(max_ite));
        for (uint32_t ite = 0; ite < max_ite; ++ite) {
            rule.begin_ite(static_cast<int>(ite));
            for (size_t c = 0; c < ctx->n_checks; ++c) {
                const uint32_t start = ctx->chk_offsets[c];
                const uint32_t end = ctx->chk_offsets[c + 1];
                const int deg = static_cast<int>(end - start);

                rule.begin_chk_node_in(static_cast<int>(c), deg);
                for (int p = 0; p < deg; ++p) {
                    const uint32_t e = start + static_cast<uint32_t>(p);
                    const float c_val = ctx->post_f32[ctx->chk_vars[e]] - ctx->chk_msg_f32[e];
                    ctx->contrib_f32[p] = c_val;
                    rule.compute_chk_node_in(p, c_val);
                }
                rule.end_chk_node_in();

                rule.begin_chk_node_out(static_cast<int>(c), deg);
                for (int p = 0; p < deg; ++p) {
                    const uint32_t e = start + static_cast<uint32_t>(p);
                    const float new_msg = rule.compute_chk_node_out(p, ctx->contrib_f32[p]);
                    ctx->chk_msg_f32[e] = new_msg;
                    ctx->post_f32[ctx->chk_vars[e]] = ctx->contrib_f32[p] + new_msg;
                }
                rule.end_chk_node_out();
            }
            rule.end_ite();
            iters_used = ite + 1;
            if (early_exit && syndrome_satisfied_f32(ctx)) {
                break;
            }
        }
        rule.end_decoding();
    }

    for (size_t v = 0; v < ctx->n_vars; ++v) {
        out_hard[v] = (ctx->post_f32[v] < 0.0f) ? 1 : 0;
    }
    return iters_used;
}

uint32_t
ldpc_aff3ct_flooding_spa_f32(Aff3ctLdpcContext* ctx,
                             const float* ch_llr,
                             uint32_t max_ite,
                             bool early_exit,
                             uint8_t* out_hard)
{
    auto& rule = ctx->spa_rule;
    std::fill(ctx->chk_msg_f32.begin(), ctx->chk_msg_f32.end(), 0.0f);
    std::copy_n(ch_llr, ctx->n_vars, ctx->post_f32.begin());

    uint32_t iters_used = 0;
    if (!early_exit || !syndrome_satisfied_f32(ctx)) {
        rule.begin_decoding(static_cast<int>(max_ite));
        for (uint32_t ite = 0; ite < max_ite; ++ite) {
            rule.begin_ite(static_cast<int>(ite));

            for (size_t v = 0; v < ctx->n_vars; ++v) {
                const uint32_t start = ctx->var_offsets[v];
                const uint32_t end = ctx->var_offsets[v + 1];
                float total = ch_llr[v];
                for (uint32_t k = start; k < end; ++k) {
                    total += ctx->chk_msg_f32[ctx->var_edges[k]];
                }
                ctx->post_f32[v] = total;
                for (uint32_t k = start; k < end; ++k) {
                    const uint32_t e = ctx->var_edges[k];
                    ctx->var_msg_f32[e] = total - ctx->chk_msg_f32[e];
                }
            }

            for (size_t c = 0; c < ctx->n_checks; ++c) {
                const uint32_t start = ctx->chk_offsets[c];
                const uint32_t end = ctx->chk_offsets[c + 1];
                const int deg = static_cast<int>(end - start);

                rule.begin_chk_node_in(static_cast<int>(c), deg);
                for (int p = 0; p < deg; ++p) {
                    const uint32_t e = start + static_cast<uint32_t>(p);
                    rule.compute_chk_node_in(p, ctx->var_msg_f32[e]);
                }
                rule.end_chk_node_in();

                rule.begin_chk_node_out(static_cast<int>(c), deg);
                for (int p = 0; p < deg; ++p) {
                    const uint32_t e = start + static_cast<uint32_t>(p);
                    ctx->chk_msg_f32[e] = rule.compute_chk_node_out(p, ctx->var_msg_f32[e]);
                }
                rule.end_chk_node_out();
            }

            rule.end_ite();
            iters_used = ite + 1;

            for (size_t v = 0; v < ctx->n_vars; ++v) {
                const uint32_t start = ctx->var_offsets[v];
                const uint32_t end = ctx->var_offsets[v + 1];
                float total = ch_llr[v];
                for (uint32_t k = start; k < end; ++k) {
                    total += ctx->chk_msg_f32[ctx->var_edges[k]];
                }
                ctx->post_f32[v] = total;
            }
            if (early_exit && syndrome_satisfied_f32(ctx)) {
                break;
            }
        }
        rule.end_decoding();
    }

    for (size_t v = 0; v < ctx->n_vars; ++v) {
        out_hard[v] = (ctx->post_f32[v] < 0.0f) ? 1 : 0;
    }
    return iters_used;
}

} // extern "C"
