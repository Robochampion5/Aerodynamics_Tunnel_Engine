#include <vector>
#include <array>
#include <utility>
#include <cmath>
#include <cstdint>
#include <cstring>

// ===========================================================================
// D2Q9 MRT Lattice Boltzmann Engine with Bouzidi Interpolation
// ===========================================================================
// SoA layout, 1D flattened arrays, zero-copy memory export for Wasm.
// Ordering: 0:Center, 1:E, 2:N, 3:W, 4:S, 5:NE, 6:NW, 7:SW, 8:SE
// ===========================================================================

class LatticeEngine {
private:
    int width;
    int height;
    int num_cells;

    // Distribution functions: SoA layout, size = 9 * num_cells
    // f_in[i * num_cells + idx] = population i at cell idx
    std::vector<float> f_in;
    std::vector<float> f_out;

    // -----------------------------------------------------------------------
    // Bouzidi boundary data
    // -----------------------------------------------------------------------
    // solid[idx] = 1 if node is inside solid body, 0 if fluid
    std::vector<uint8_t> solid;

    // For each lattice link (i, idx) where fluid node streams toward a solid:
    //   q_dist[i * num_cells + idx] = fractional distance to the true boundary
    //                                  in [0, 1], or -1.0f if not a boundary link.
    // Only allocated when set_boundary() is called.
    std::vector<float> q_dist;

    // -----------------------------------------------------------------------
    // D2Q9 lattice constants (ground-truth from verified Python reference)
    // -----------------------------------------------------------------------
    // Ordering: 0:Center, 1:E, 2:N, 3:W, 4:S, 5:NE, 6:NW, 7:SW, 8:SE
    static constexpr std::array<float, 9> w = {
        4.0f/9.0f,
        1.0f/9.0f, 1.0f/9.0f, 1.0f/9.0f, 1.0f/9.0f,
        1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f
    };

    static constexpr std::array<int, 9> cx = { 0,  1,  0, -1,  0,  1, -1, -1,  1 };
    static constexpr std::array<int, 9> cy = { 0,  0,  1,  0, -1,  1,  1, -1, -1 };

    // Opposite direction indices for bounce-back: opp[i] is the reverse of i
    static constexpr std::array<int, 9> opp = { 0, 3, 4, 1, 2, 7, 8, 5, 6 };

    // The M matrix rows are hardcoded in the moment computation below.
    // The M_inv columns are hardcoded in the back-transformation below.

public:
    // Macroscopic fields — public for Wasm pointer export
    std::vector<float> rho;
    std::vector<float> u_x;
    std::vector<float> u_y;

    // Drag/lift force accumulators (momentum exchange method)
    float force_x;
    float force_y;

public:
    LatticeEngine(int w_, int h_)
        : width(w_), height(h_), num_cells(w_ * h_),
          force_x(0.0f), force_y(0.0f)
    {
        f_in.resize(9 * num_cells, 0.0f);
        f_out.resize(9 * num_cells, 0.0f);

        rho.resize(num_cells, 0.0f);
        u_x.resize(num_cells, 0.0f);
        u_y.resize(num_cells, 0.0f);

        solid.resize(num_cells, 0);
        q_dist.resize(9 * num_cells, -1.0f);
    }

    // -------------------------------------------------------------------
    // Initialize: uniform density = 1, uniform horizontal velocity
    // -------------------------------------------------------------------
    void initialize(float initial_velocity_x) {
        force_x = 0.0f;
        force_y = 0.0f;

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int idx = y * width + x;

                rho[idx] = 1.0f;
                u_x[idx] = initial_velocity_x;
                u_y[idx] = 0.0f;

                float ux_l = u_x[idx];
                float uy_l = u_y[idx];
                float u_sq = ux_l * ux_l + uy_l * uy_l;

                for (int i = 0; i < 9; ++i) {
                    float cu = static_cast<float>(cx[i]) * ux_l
                             + static_cast<float>(cy[i]) * uy_l;
                    f_in[i * num_cells + idx] =
                        w[i] * rho[idx] * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * u_sq);
                }
            }
        }
    }

    // -------------------------------------------------------------------
    // Set boundary: solid mask + fractional distance q for Bouzidi
    //
    // solid_mask: uint8_t[num_cells], 1 = solid, 0 = fluid
    // q_array:    float[9 * num_cells], per-link fractional distance in
    //             [0,1] for boundary links, -1.0 for non-boundary links.
    //             Layout: q_array[i * num_cells + idx]
    //
    // If q_array is nullptr, the engine will auto-compute q = 0.5 for
    // every fluid→solid link (standard half-way bounce-back fallback).
    // -------------------------------------------------------------------
    void set_boundary(const uint8_t* solid_mask, const float* q_array) {
        std::memcpy(solid.data(), solid_mask, num_cells * sizeof(uint8_t));

        if (q_array != nullptr) {
            std::memcpy(q_dist.data(), q_array, 9 * num_cells * sizeof(float));
        } else {
            // Auto-generate q = 0.5 for every fluid→solid link
            for (int i = 0; i < 9; ++i) {
                for (int idx = 0; idx < num_cells; ++idx) {
                    int x = idx % width;
                    int y = idx / width;
                    int nx = x + cx[i];
                    int ny = y + cy[i];

                    if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        int n_idx = ny * width + nx;
                        if (!solid[idx] && solid[n_idx]) {
                            q_dist[i * num_cells + idx] = 0.5f;
                        } else {
                            q_dist[i * num_cells + idx] = -1.0f;
                        }
                    } else {
                        q_dist[i * num_cells + idx] = -1.0f;
                    }
                }
            }
        }

        // Zero out distribution functions inside solid nodes
        for (int idx = 0; idx < num_cells; ++idx) {
            if (solid[idx]) {
                rho[idx] = 1.0f;
                u_x[idx] = 0.0f;
                u_y[idx] = 0.0f;
                for (int i = 0; i < 9; ++i) {
                    f_in[i * num_cells + idx] = w[i];
                }
            }
        }
    }

    // -------------------------------------------------------------------
    // MRT Collision + Streaming + Bouzidi Interpolated Bounce-Back
    // -------------------------------------------------------------------
    void step(const std::array<float, 9>& S, float inlet_velocity) {
        force_x = 0.0f;
        force_y = 0.0f;

        // ===============================================================
        // PASS 1: MRT Collision on fluid nodes → write post-collision
        //         values into f_out at streamed neighbor locations
        //         (push-streaming for non-boundary links)
        // ===============================================================
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int idx = y * width + x;

                // Skip solid interior nodes
                if (solid[idx]) continue;

                // --- Zou-He inlet (x == 0) ---
                if (x == 0) {
                    float ux0 = inlet_velocity;
                    float uy0 = 0.0f;
                    float rho_in = (f_in[0 * num_cells + idx]
                                  + f_in[2 * num_cells + idx]
                                  + f_in[4 * num_cells + idx]
                                  + 2.0f * (f_in[3 * num_cells + idx]
                                          + f_in[6 * num_cells + idx]
                                          + f_in[7 * num_cells + idx]))
                                 / (1.0f - ux0);

                    rho[idx] = rho_in;
                    u_x[idx] = ux0;
                    u_y[idx] = uy0;

                    float ru = rho_in * ux0;
                    f_in[1 * num_cells + idx] = f_in[3 * num_cells + idx] + (2.0f / 3.0f) * ru;
                    f_in[5 * num_cells + idx] = f_in[7 * num_cells + idx] + (1.0f / 6.0f) * ru
                        - 0.5f * (f_in[2 * num_cells + idx] - f_in[4 * num_cells + idx]);
                    f_in[8 * num_cells + idx] = f_in[6 * num_cells + idx] + (1.0f / 6.0f) * ru
                        + 0.5f * (f_in[2 * num_cells + idx] - f_in[4 * num_cells + idx]);
                }

                // --- Zou-He outlet (x == width - 1): zero-gradient ---
                if (x == width - 1) {
                    for (int i = 0; i < 9; ++i) {
                        f_in[i * num_cells + idx] = f_in[i * num_cells + idx - 1];
                    }
                    // Recompute macros from copied distributions
                }

                // Read 9 populations from f_in
                float f[9];
                for (int i = 0; i < 9; ++i) {
                    f[i] = f_in[i * num_cells + idx];
                }

                // Compute macroscopic quantities
                float local_rho = f[0] + f[1] + f[2] + f[3] + f[4]
                                + f[5] + f[6] + f[7] + f[8];
                float inv_rho = 1.0f / local_rho;
                float local_ux = ((f[1] + f[5] + f[8]) - (f[3] + f[6] + f[7])) * inv_rho;
                float local_uy = ((f[2] + f[5] + f[6]) - (f[4] + f[7] + f[8])) * inv_rho;

                rho[idx] = local_rho;
                u_x[idx] = local_ux;
                u_y[idx] = local_uy;

                // Equilibrium
                float feq[9];
                float u_sq = local_ux * local_ux + local_uy * local_uy;
                for (int i = 0; i < 9; ++i) {
                    float cu = static_cast<float>(cx[i]) * local_ux
                             + static_cast<float>(cy[i]) * local_uy;
                    feq[i] = w[i] * local_rho * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * u_sq);
                }

                // -------------------------------------------------------
                // MRT: Transform to moment space (M * f) — fully unrolled
                // -------------------------------------------------------
                float m[9];
                m[0] =  f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
                m[1] = -4.0f*f[0] - f[1] - f[2] - f[3] - f[4] + 2.0f*(f[5] + f[6] + f[7] + f[8]);
                m[2] =  4.0f*f[0] - 2.0f*(f[1] + f[2] + f[3] + f[4]) + (f[5] + f[6] + f[7] + f[8]);
                m[3] =  f[1] - f[3] + f[5] - f[6] - f[7] + f[8];
                m[4] = -2.0f*f[1] + 2.0f*f[3] + f[5] - f[6] - f[7] + f[8];
                m[5] =  f[2] - f[4] + f[5] + f[6] - f[7] - f[8];
                m[6] = -2.0f*f[2] + 2.0f*f[4] + f[5] + f[6] - f[7] - f[8];
                m[7] =  f[1] - f[2] + f[3] - f[4];
                m[8] =  f[5] - f[6] + f[7] - f[8];

                float meq[9];
                meq[0] =  feq[0] + feq[1] + feq[2] + feq[3] + feq[4] + feq[5] + feq[6] + feq[7] + feq[8];
                meq[1] = -4.0f*feq[0] - feq[1] - feq[2] - feq[3] - feq[4] + 2.0f*(feq[5] + feq[6] + feq[7] + feq[8]);
                meq[2] =  4.0f*feq[0] - 2.0f*(feq[1] + feq[2] + feq[3] + feq[4]) + (feq[5] + feq[6] + feq[7] + feq[8]);
                meq[3] =  feq[1] - feq[3] + feq[5] - feq[6] - feq[7] + feq[8];
                meq[4] = -2.0f*feq[1] + 2.0f*feq[3] + feq[5] - feq[6] - feq[7] + feq[8];
                meq[5] =  feq[2] - feq[4] + feq[5] + feq[6] - feq[7] - feq[8];
                meq[6] = -2.0f*feq[2] + 2.0f*feq[4] + feq[5] + feq[6] - feq[7] - feq[8];
                meq[7] =  feq[1] - feq[2] + feq[3] - feq[4];
                meq[8] =  feq[5] - feq[6] + feq[7] - feq[8];

                // Relax in moment space: m_col = m - S*(m - meq)
                float m_col[9];
                for (int i = 0; i < 9; ++i) {
                    m_col[i] = m[i] - S[i] * (m[i] - meq[i]);
                }

                // -------------------------------------------------------
                // M_inv * m_col — fully unrolled back-transformation
                // -------------------------------------------------------
                float f_post[9];
                f_post[0] = (1.0f/9.0f)*m_col[0] - (1.0f/9.0f)*m_col[1] + (1.0f/9.0f)*m_col[2];
                f_post[1] = (1.0f/9.0f)*m_col[0] - (1.0f/36.0f)*m_col[1] - (1.0f/18.0f)*m_col[2]
                          + (1.0f/6.0f)*m_col[3] - (1.0f/6.0f)*m_col[4] + (1.0f/4.0f)*m_col[7];
                f_post[2] = (1.0f/9.0f)*m_col[0] - (1.0f/36.0f)*m_col[1] - (1.0f/18.0f)*m_col[2]
                          + (1.0f/6.0f)*m_col[5] - (1.0f/6.0f)*m_col[6] - (1.0f/4.0f)*m_col[7];
                f_post[3] = (1.0f/9.0f)*m_col[0] - (1.0f/36.0f)*m_col[1] - (1.0f/18.0f)*m_col[2]
                          - (1.0f/6.0f)*m_col[3] + (1.0f/6.0f)*m_col[4] + (1.0f/4.0f)*m_col[7];
                f_post[4] = (1.0f/9.0f)*m_col[0] - (1.0f/36.0f)*m_col[1] - (1.0f/18.0f)*m_col[2]
                          - (1.0f/6.0f)*m_col[5] + (1.0f/6.0f)*m_col[6] - (1.0f/4.0f)*m_col[7];
                f_post[5] = (1.0f/9.0f)*m_col[0] + (1.0f/18.0f)*m_col[1] + (1.0f/36.0f)*m_col[2]
                          + (1.0f/6.0f)*m_col[3] + (1.0f/12.0f)*m_col[4]
                          + (1.0f/6.0f)*m_col[5] + (1.0f/12.0f)*m_col[6] + (1.0f/4.0f)*m_col[8];
                f_post[6] = (1.0f/9.0f)*m_col[0] + (1.0f/18.0f)*m_col[1] + (1.0f/36.0f)*m_col[2]
                          - (1.0f/6.0f)*m_col[3] - (1.0f/12.0f)*m_col[4]
                          + (1.0f/6.0f)*m_col[5] + (1.0f/12.0f)*m_col[6] - (1.0f/4.0f)*m_col[8];
                f_post[7] = (1.0f/9.0f)*m_col[0] + (1.0f/18.0f)*m_col[1] + (1.0f/36.0f)*m_col[2]
                          - (1.0f/6.0f)*m_col[3] - (1.0f/12.0f)*m_col[4]
                          - (1.0f/6.0f)*m_col[5] - (1.0f/12.0f)*m_col[6] + (1.0f/4.0f)*m_col[8];
                f_post[8] = (1.0f/9.0f)*m_col[0] + (1.0f/18.0f)*m_col[1] + (1.0f/36.0f)*m_col[2]
                          + (1.0f/6.0f)*m_col[3] + (1.0f/12.0f)*m_col[4]
                          - (1.0f/6.0f)*m_col[5] - (1.0f/12.0f)*m_col[6] - (1.0f/4.0f)*m_col[8];

                // -------------------------------------------------------
                // Push-streaming with Bouzidi interpolated bounce-back
                // -------------------------------------------------------
                for (int i = 0; i < 9; ++i) {
                    int nx = x + cx[i];
                    int ny = y + cy[i];

                    // Clamp to domain (non-periodic for wind tunnel)
                    if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                        // Wall: simple bounce-back on domain edges (top/bottom)
                        f_out[opp[i] * num_cells + idx] = f_post[i];
                        continue;
                    }

                    int n_idx = ny * width + nx;

                    float q = q_dist[i * num_cells + idx];

                    if (q >= 0.0f) {
                        // ---------------------------------------------------
                        // BOUZIDI INTERPOLATED BOUNCE-BACK
                        //
                        // The boundary wall sits at fraction q ∈ (0,1] along
                        // the link from fluid node (x,y) toward (nx,ny).
                        //
                        // Two cases (Bouzidi et al., 2001):
                        //   q <= 0.5:  f_bar_i = 2q * f_post[i]
                        //              + (1 - 2q) * f_post_neighbor[i]
                        //              → but neighbor is inside the solid, so
                        //              we use the pre-collision value at idx
                        //              in the opposite direction as proxy.
                        //
                        //   q > 0.5:   f_bar_i = (1/(2q)) * f_post[i]
                        //              + (1 - 1/(2q)) * f_post[opp[i]] at idx
                        //
                        // The result is stored as the incoming population
                        // from direction opp[i] at the fluid node idx.
                        // ---------------------------------------------------
                        int oi = opp[i];
                        float f_bounce;

                        if (q <= 0.5f) {
                            // Use the pre-collision population at the
                            // current node in direction i as the
                            // "upstream" interpolation point.
                            float f_pre_i = f_in[i * num_cells + idx];
                            f_bounce = 2.0f * q * f_post[i]
                                     + (1.0f - 2.0f * q) * f_pre_i;
                        } else {
                            // Interpolate between post-collision in direction i
                            // and post-collision in the opposite direction at
                            // the same node (both known fluid values).
                            float inv2q = 1.0f / (2.0f * q);
                            f_bounce = inv2q * f_post[i]
                                     + (1.0f - inv2q) * f_post[oi];
                        }

                        f_out[oi * num_cells + idx] = f_bounce;

                        // Momentum exchange for force computation
                        // F = sum over boundary links of (c_i * (f_post[i] + f_bounce))
                        force_x += static_cast<float>(cx[i]) * (f_post[i] + f_bounce);
                        force_y += static_cast<float>(cy[i]) * (f_post[i] + f_bounce);
                    } else if (solid[n_idx]) {
                        // Neighbor is solid but no q data — fallback:
                        // standard half-way bounce-back (q = 0.5)
                        f_out[opp[i] * num_cells + idx] = f_post[i];

                        force_x += static_cast<float>(cx[i]) * 2.0f * f_post[i];
                        force_y += static_cast<float>(cy[i]) * 2.0f * f_post[i];
                    } else {
                        // Normal streaming to fluid neighbor
                        f_out[i * num_cells + n_idx] = f_post[i];
                    }
                }
            }
        }

        // Top/bottom walls: full-way bounce-back for channel flow
        for (int x = 0; x < width; ++x) {
            int idx_bot = 0 * width + x;        // y = 0
            int idx_top = (height - 1) * width + x;  // y = height-1

            // Bottom wall
            f_out[2 * num_cells + idx_bot] = f_out[4 * num_cells + idx_bot];
            f_out[5 * num_cells + idx_bot] = f_out[7 * num_cells + idx_bot];
            f_out[6 * num_cells + idx_bot] = f_out[8 * num_cells + idx_bot];

            // Top wall
            f_out[4 * num_cells + idx_top] = f_out[2 * num_cells + idx_top];
            f_out[7 * num_cells + idx_top] = f_out[5 * num_cells + idx_top];
            f_out[8 * num_cells + idx_top] = f_out[6 * num_cells + idx_top];
        }

        // Swap buffers via pointer exchange (O(1), no copy)
        std::swap(f_in, f_out);
    }

    // -------------------------------------------------------------------
    // Accessors
    // -------------------------------------------------------------------
    int get_width() const { return width; }
    int get_height() const { return height; }
    int get_num_cells() const { return num_cells; }
};

// ===========================================================================
// Wasm extern "C" API
// ===========================================================================
extern "C" {
    LatticeEngine* engine = nullptr;

    void init_engine(int width, int height, float initial_velocity_x) {
        if (engine != nullptr) {
            delete engine;
        }
        engine = new LatticeEngine(width, height);
        engine->initialize(initial_velocity_x);
    }

    // step_engine now takes inlet_velocity for Zou-He BCs
    void step_engine(float s0, float s1, float s2, float s3,
                     float s4, float s5, float s6, float s7, float s8,
                     float inlet_velocity)
    {
        if (engine != nullptr) {
            std::array<float, 9> S = {s0, s1, s2, s3, s4, s5, s6, s7, s8};
            engine->step(S, inlet_velocity);
        }
    }

    // -------------------------------------------------------------------
    // Bouzidi boundary definition entry point
    //
    // solid_ptr: pointer to uint8_t[width*height] in Wasm linear memory
    // q_ptr:     pointer to float[9*width*height] in Wasm linear memory
    //            pass 0 for auto-computed q = 0.5 (half-way bounce-back)
    // -------------------------------------------------------------------
    void set_boundary(uintptr_t solid_ptr, uintptr_t q_ptr) {
        if (engine == nullptr) return;

        const uint8_t* s = reinterpret_cast<const uint8_t*>(solid_ptr);
        const float* q = (q_ptr != 0) ? reinterpret_cast<const float*>(q_ptr) : nullptr;
        engine->set_boundary(s, q);
    }

    // -------------------------------------------------------------------
    // Zero-Copy Memory Pointers
    // -------------------------------------------------------------------
    uintptr_t get_ux_ptr() {
        return reinterpret_cast<uintptr_t>(engine->u_x.data());
    }

    uintptr_t get_uy_ptr() {
        return reinterpret_cast<uintptr_t>(engine->u_y.data());
    }

    uintptr_t get_rho_ptr() {
        return reinterpret_cast<uintptr_t>(engine->rho.data());
    }

    float get_force_x() {
        return engine ? engine->force_x : 0.0f;
    }

    float get_force_y() {
        return engine ? engine->force_y : 0.0f;
    }

    int get_width() {
        return engine ? engine->get_width() : 0;
    }

    int get_height() {
        return engine ? engine->get_height() : 0;
    }

    int get_num_cells() {
        return engine ? engine->get_num_cells() : 0;
    }

    // -------------------------------------------------------------------
    // malloc/free are exported by Emscripten automatically with
    // -sEXPORTED_FUNCTIONS, but we expose wrappers for clarity.
    // The JS side allocates into Wasm memory, writes the solid mask
    // and q array there, then calls set_boundary with those pointers.
    // -------------------------------------------------------------------
}
