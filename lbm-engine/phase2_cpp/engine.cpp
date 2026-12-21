// ===========================================================================
// D2Q9 MRT Lattice Boltzmann Engine with Bouzidi Interpolated Bounce-Back
// ===========================================================================
//  * Strict Structure-of-Arrays: f[i * N + idx], idx = y * W + x
//  * FP32 everywhere (halves memory bandwidth vs. double)
//  * Fused collide + push-stream in a single pass over the lattice
//  * Fully unrolled MRT: no matrix loops; equilibrium moments are written
//    in closed form in moment space
//  * Cell-type map: interior fluid cells take a branch-free fast path; only
//    domain-edge and near-wall cells take the checked slow path
//  * Bouzidi linear interpolation (q < 1/2 and q >= 1/2) executed as a
//    post-pass over a compact link list, so the q < 1/2 branch can use the
//    true post-collision population of the upstream fluid node
//  * Momentum-exchange drag/lift on the immersed body
//  * Optional persistent thread pool (Emscripten pthreads / native threads)
//
// Velocity ordering: 0:C, 1:E, 2:N, 3:W, 4:S, 5:NE, 6:NW, 7:SW, 8:SE
// Tunnel: Zou-He velocity inlet (x = 0), extrapolation outlet (x = W-1),
//         free-slip (specular) floor and ceiling.
// ===========================================================================

#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

#if defined(LBM_THREADS)
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#endif

namespace {

constexpr int   CX[9]  = { 0, 1, 0, -1,  0, 1, -1, -1,  1 };
constexpr int   CY[9]  = { 0, 0, 1,  0, -1, 1,  1, -1, -1 };
constexpr int   OPP[9] = { 0, 3, 4, 1, 2, 7, 8, 5, 6 };
// Specular reflection off a horizontal wall: flips the y component
constexpr int   MIRROR_Y[9] = { 0, 1, 4, 3, 2, 8, 7, 6, 5 };
constexpr float W9[9] = {
    4.0f / 9.0f,
    1.0f / 9.0f,  1.0f / 9.0f,  1.0f / 9.0f,  1.0f / 9.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f
};

enum CellType : uint8_t {
    CELL_FLUID    = 0,   // interior fluid: unconditional fast path
    CELL_SOLID    = 1,   // inside the body: skipped
    CELL_BOUNDARY = 2    // fluid on the domain edge or next to a solid
};

struct Link {
    int32_t idx;     // fluid node
    int32_t dir;     // lattice direction pointing into the solid
    float   q;       // fractional wall distance along the link, (0, 1]
    int32_t up;      // upstream fluid node idx - c_dir, or -1 if unusable
};

// s7 = s8 = 1/tau0 set the molecular viscosity. smag = 18 * C_s^2 enables
// the Smagorinsky LES sub-grid model (0 disables it).
struct Relax { float s1, s2, s4, s6, s7, s8; float smag; float tau0; };

#if defined(__GNUC__)
#define LBM_INLINE inline __attribute__((always_inline))
#else
#define LBM_INLINE inline
#endif

// ---------------------------------------------------------------------------
// Fully unrolled MRT collision (Lallemand & Luo 2000 moment basis).
// Moments: rho, e, eps, jx, qx, jy, qy, pxx, pxy.
// rho, jx, jy are conserved; only the 6 non-conserved moments relax.
// ---------------------------------------------------------------------------
LBM_INLINE void mrt_collide(const float f[9], float out[9], const Relax& R,
                            float& rho_o, float& ux_o, float& uy_o,
                            float tau_add = 0.0f)
{
    const float f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3], f4 = f[4];
    const float f5 = f[5], f6 = f[6], f7 = f[7], f8 = f[8];

    const float sAx = f1 + f2 + f3 + f4;   // axis sum
    const float sDg = f5 + f6 + f7 + f8;   // diagonal sum

    const float rho = f0 + sAx + sDg;
    const float jx  = (f1 + f5 + f8) - (f3 + f6 + f7);
    const float jy  = (f2 + f5 + f6) - (f4 + f7 + f8);

    // M * f (non-conserved rows only)
    const float e   = -4.0f * f0 - sAx + 2.0f * sDg;
    const float eps =  4.0f * f0 - 2.0f * sAx + sDg;
    const float qx  = -2.0f * f1 + 2.0f * f3 + f5 - f6 - f7 + f8;
    const float qy  = -2.0f * f2 + 2.0f * f4 + f5 + f6 - f7 - f8;
    const float pxx =  f1 - f2 + f3 - f4;
    const float pxy =  f5 - f6 + f7 - f8;

    // Equilibrium moments (closed form)
    const float inv_rho = 1.0f / rho;
    const float jx2 = jx * jx, jy2 = jy * jy;
    const float j2r = (jx2 + jy2) * inv_rho;
    const float e_eq   = -2.0f * rho + 3.0f * j2r;
    const float eps_eq =  rho - 3.0f * j2r;
    const float qx_eq  = -jx;
    const float qy_eq  = -jy;
    const float pxx_eq = (jx2 - jy2) * inv_rho;
    const float pxy_eq = jx * jy * inv_rho;

    // Relaxation  m* = m - S (m - m_eq)
    const float me  = e   - R.s1 * (e   - e_eq);
    const float mep = eps - R.s2 * (eps - eps_eq);
    const float mqx = qx  - R.s4 * (qx  - qx_eq);
    const float mqy = qy  - R.s6 * (qy  - qy_eq);
    // Stress relaxation, optionally with Smagorinsky eddy viscosity computed
    // from the local non-equilibrium momentum flux Pi_neq:
    //   tr(Pi_neq) = (e - e_eq)/3,  Pxx-Pyy = pxx - pxx_eq,  Pxy = pxy - pxy_eq
    //   tau_eff = (tau0 + sqrt(tau0^2 + 18 C^2 |Pi_neq| / rho)) / 2
    // tau_add > 0 inside the outlet sponge layer (extra damping).
    float s7 = R.s7, s8 = R.s8;
    if (R.smag > 0.0f || tau_add > 0.0f) {
        const float tau0 = R.tau0 + tau_add;
        const float tr  = (e - e_eq) * (1.0f / 3.0f);
        const float dxy = pxx - pxx_eq;
        const float pxn = 0.5f * (tr + dxy);
        const float pyn = 0.5f * (tr - dxy);
        const float pxyn = pxy - pxy_eq;
        const float Q = std::sqrt(2.0f * (pxn * pxn + pyn * pyn + 2.0f * pxyn * pxyn));
        const float tau = 0.5f * (tau0 + std::sqrt(tau0 * tau0 + R.smag * Q * inv_rho));
        s7 = s8 = 1.0f / tau;
    }
    const float mpx = pxx - s7 * (pxx - pxx_eq);
    const float mpy = pxy - s8 * (pxy - pxy_eq);

    // M^-1 * m*  (hardcoded algebra)
    const float a    = rho * (1.0f / 9.0f);
    const float jx6  = jx  * (1.0f / 6.0f);
    const float jy6  = jy  * (1.0f / 6.0f);
    const float qx6  = mqx * (1.0f / 6.0f);
    const float qy6  = mqy * (1.0f / 6.0f);
    const float qx12 = mqx * (1.0f / 12.0f);
    const float qy12 = mqy * (1.0f / 12.0f);
    const float px4  = mpx * 0.25f;
    const float py4  = mpy * 0.25f;

    const float axis = a - me * (1.0f / 36.0f) - mep * (1.0f / 18.0f);
    const float diag = a + me * (1.0f / 18.0f) + mep * (1.0f / 36.0f);

    out[0] = a - me * (1.0f / 9.0f) + mep * (1.0f / 9.0f);
    out[1] = axis + jx6 - qx6 + px4;
    out[2] = axis + jy6 - qy6 - px4;
    out[3] = axis - jx6 + qx6 + px4;
    out[4] = axis - jy6 + qy6 - px4;
    out[5] = diag + jx6 + qx12 + jy6 + qy12 + py4;
    out[6] = diag - jx6 - qx12 + jy6 + qy12 - py4;
    out[7] = diag - jx6 - qx12 - jy6 - qy12 + py4;
    out[8] = diag + jx6 + qx12 - jy6 - qy12 - py4;

    rho_o = rho;
    ux_o  = jx * inv_rho;
    uy_o  = jy * inv_rho;
}

// ---------------------------------------------------------------------------
// Minimal persistent thread pool (blocking, generation-counted).
// The caller (the Web Worker running step_batch) participates as thread 0.
// ---------------------------------------------------------------------------
#if defined(LBM_THREADS)
class ThreadPool {
public:
    explicit ThreadPool(int n) : n_(std::max(1, n)) {
        for (int t = 1; t < n_; ++t) workers_.emplace_back([this, t] { loop(t); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            quit_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) w.join();
    }

    template <class F>
    void run(F&& fn) {
        if (n_ == 1) { fn(0); return; }
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = [&fn](int t) { fn(t); };
            pending_ = n_ - 1;
            ++gen_;
        }
        cv_start_.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lk(m_);
        cv_done_.wait(lk, [this] { return pending_ == 0; });
    }

private:
    void loop(int t) {
        uint64_t seen = 0;
        for (;;) {
            std::function<void(int)> job;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_start_.wait(lk, [&] { return gen_ != seen; });
                seen = gen_;
                if (quit_) return;
                job = job_;
            }
            job(t);
            {
                std::lock_guard<std::mutex> lk(m_);
                if (--pending_ == 0) cv_done_.notify_one();
            }
        }
    }

    int n_;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_start_, cv_done_;
    std::function<void(int)> job_;
    uint64_t gen_ = 0;
    int pending_ = 0;
    bool quit_ = false;
};
#endif

} // namespace

// ===========================================================================
// LatticeEngine
// ===========================================================================
class LatticeEngine {
public:
    LatticeEngine(int w, int h, int threads)
        : W(w), H(h), N(w * h)
    {
        f_in.assign(9 * (size_t)N, 0.0f);
        f_out.assign(9 * (size_t)N, 0.0f);
        rho.assign(N, 1.0f);
        u_x.assign(N, 0.0f);
        u_y.assign(N, 0.0f);
        display.assign(2 * 3 * (size_t)N, 0.0f);
        solid.assign(N, 0);
        type.assign(N, CELL_FLUID);
        q_dist.assign(9 * (size_t)N, -1.0f);

#if defined(LBM_THREADS)
        nthreads = std::max(1, std::min(threads, H / 8));
        pool = new ThreadPool(nthreads);
#else
        (void)threads;
        nthreads = 1;
#endif
        // Outlet sponge: relaxation time grows quadratically over the last
        // ~8% of the tunnel so vortices and acoustic waves are absorbed
        // instead of reflecting off the open boundary.
        sponge.assign(W, 0.0f);
        const int Ls = std::max(16, W / 12);
        for (int x = W - Ls; x < W; ++x) {
            const float t = float(x - (W - Ls)) / float(Ls);
            sponge[x] = 0.6f * t * t;
        }
        part_mass.assign(nthreads, 0.0);
        part_umax.assign(nthreads, 0.0f);
        rebuild_cell_types();
    }

    ~LatticeEngine() {
#if defined(LBM_THREADS)
        delete pool;
#endif
    }

    // -------------------------------------------------------------------
    // Uniform free stream at density 1 (solid nodes at rest)
    // -------------------------------------------------------------------
    void initialize(float u0) {
        force_x = force_y = 0.0f;
        steps = 0;
        for (int idx = 0; idx < N; ++idx) {
            const float ux = solid[idx] ? 0.0f : u0;
            rho[idx] = 1.0f;
            u_x[idx] = ux;
            u_y[idx] = 0.0f;
            for (int i = 0; i < 9; ++i) {
                const float cu = CX[i] * ux;
                const float feq = W9[i] * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * ux * ux);
                f_in[(size_t)i * N + idx]  = feq;
                f_out[(size_t)i * N + idx] = feq;
            }
        }
        mass = (float)N;
        max_speed = u0;
        publish_display();
    }

    // -------------------------------------------------------------------
    // Body definition. solid_mask: uint8[N]; q_array: float[9N] or null
    // (null => q = 0.5 on every fluid->solid link, i.e. half-way BB).
    // -------------------------------------------------------------------
    void set_boundary(const uint8_t* solid_mask, const float* q_array) {
        for (int idx = 0; idx < N; ++idx) solid[idx] = solid_mask[idx] ? 1 : 0;

        if (q_array) {
            std::memcpy(q_dist.data(), q_array, sizeof(float) * 9 * (size_t)N);
        } else {
            std::fill(q_dist.begin(), q_dist.end(), -1.0f);
        }

        rebuild_cell_types();

        // Compact Bouzidi link list (row-major cell order, ascending direction:
        // must match the link_start bookkeeping in rebuild_cell_types()).
        links.clear();
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int idx = y * W + x;
                if (solid[idx]) continue;
                for (int i = 1; i < 9; ++i) {
                    const int nx = x + CX[i], ny = y + CY[i];
                    if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                    if (!solid[ny * W + nx]) continue;
                    float q = q_dist[(size_t)i * N + idx];
                    if (!(q > 0.0f && q <= 1.0f)) q = 0.5f;
                    q = std::min(std::max(q, 1e-3f), 1.0f);
                    const int ux = x - CX[i], uy = y - CY[i];
                    int up = -1;
                    if (ux >= 0 && ux < W && uy >= 0 && uy < H && !solid[uy * W + ux]) {
                        up = uy * W + ux;
                    }
                    links.push_back({ idx, i, q, up });
                }
            }
        }
        link_post.assign(links.size() * 2, 0.0f);

        // Solid nodes hold rest equilibrium (they are never updated)
        for (int idx = 0; idx < N; ++idx) {
            if (!solid[idx]) continue;
            rho[idx] = 1.0f; u_x[idx] = 0.0f; u_y[idx] = 0.0f;
            for (int i = 0; i < 9; ++i) {
                f_in[(size_t)i * N + idx]  = W9[i];
                f_out[(size_t)i * N + idx] = W9[i];
            }
        }
        publish_display();
    }

    // -------------------------------------------------------------------
    // One time step. If store_macros, rho/u and the display buffer are
    // written (only needed on the last step of a render batch).
    // -------------------------------------------------------------------
    void step(const Relax& R, float u_in, bool store_macros) {
        store = store_macros;
        cur_display = store_macros ? (display_index ^ 1) : display_index;

#if defined(LBM_THREADS)
        pool->run([&](int t) { sweep_rows(t, R, u_in); });
#else
        sweep_rows(0, R, u_in);
#endif
        // ---- Bouzidi post-pass + momentum exchange ----
        double fx = 0.0, fy = 0.0;
        const size_t NN = (size_t)N;
        for (size_t k = 0; k < links.size(); ++k) {
            const Link& L = links[k];
            const int i = L.dir, oi = OPP[i];
            const float fpi  = link_post[2 * k];
            const float fpoi = link_post[2 * k + 1];
            float fb;
            if (L.q < 0.5f) {
                if (L.up >= 0) {
                    // f_out[i][idx] now holds the post-collision population
                    // streamed in from the upstream fluid node x - c_i.
                    const float fup = f_out[(size_t)i * NN + L.idx];
                    fb = 2.0f * L.q * fpi + (1.0f - 2.0f * L.q) * fup;
                } else {
                    fb = fpi;   // degenerate (one-cell-thin) gap: half-way BB
                }
            } else {
                const float inv2q = 0.5f / L.q;
                fb = inv2q * fpi + (1.0f - inv2q) * fpoi;
            }
            f_out[(size_t)oi * NN + L.idx] = fb;
            fx += CX[i] * (double)(fpi + fb);
            fy += CY[i] * (double)(fpi + fb);
        }
        force_x = (float)fx;
        force_y = (float)fy;

        std::swap(f_in, f_out);
        ++steps;

        if (store_macros) {
            double m = 0.0; float um = 0.0f;
            for (int t = 0; t < nthreads; ++t) {
                m += part_mass[t];
                um = std::max(um, part_umax[t]);
                if (part_umax[t] != part_umax[t]) um = part_umax[t];   // propagate NaN
            }
            mass = (float)m;
            max_speed = std::sqrt(um);
            display_index = cur_display;
        }
    }

    // Accessors ----------------------------------------------------------
    int width() const { return W; }
    int height() const { return H; }
    int cells() const { return N; }
    int threads() const { return nthreads; }
    int link_count() const { return (int)links.size(); }
    float* display_ptr() { return display.data() + (size_t)display_index * 3 * N; }
    const uint8_t* solid_ptr() const { return solid.data(); }

    std::vector<float> rho, u_x, u_y;
    float force_x = 0.0f, force_y = 0.0f;
    float mass = 0.0f, max_speed = 0.0f;
    uint32_t steps = 0;

private:
    void rebuild_cell_types() {
        link_start.assign(N, 0);
        int k = 0;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int idx = y * W + x;
                link_start[idx] = k;
                if (solid[idx]) { type[idx] = CELL_SOLID; continue; }
                bool edge = (x == 0 || x == W - 1 || y == 0 || y == H - 1);
                for (int i = 1; i < 9; ++i) {
                    const int nx = x + CX[i], ny = y + CY[i];
                    if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                    if (solid[ny * W + nx]) { edge = true; ++k; }
                }
                type[idx] = edge ? CELL_BOUNDARY : CELL_FLUID;
            }
        }
    }

    void publish_display() {
        for (int b = 0; b < 2; ++b) {
            float* d = display.data() + (size_t)b * 3 * N;
            for (int idx = 0; idx < N; ++idx) {
                d[3 * idx]     = u_x[idx];
                d[3 * idx + 1] = u_y[idx];
                d[3 * idx + 2] = rho[idx] - 1.0f;
            }
        }
    }

    void sweep_rows(int t, const Relax& R, float u_in) {
        const int y0 = (int)((int64_t)H * t / nthreads);
        const int y1 = (int)((int64_t)H * (t + 1) / nthreads);
        const size_t NN = (size_t)N;

        const float* __restrict fi = f_in.data();
        float* __restrict fo = f_out.data();
        float* __restrict disp = display.data() + (size_t)cur_display * 3 * NN;
        const uint8_t* __restrict ty = type.data();
        const float* __restrict sp = sponge.data();
        const bool st = store;

        double mass_acc = 0.0;
        float umax2 = 0.0f;

        // Neighbor offsets for the fast path
        const long off1 = 1, off2 = W, off3 = -1, off4 = -W;
        const long off5 = W + 1, off6 = W - 1, off7 = -W - 1, off8 = -W + 1;

        for (int y = y0; y < y1; ++y) {
            const int row = y * W;
            for (int x = 0; x < W; ++x) {
                const int idx = row + x;
                const uint8_t ct = ty[idx];
                if (ct == CELL_SOLID) continue;

                float f[9];
                if (ct == CELL_FLUID) {
                    f[0] = fi[idx];
                    f[1] = fi[1 * NN + idx]; f[2] = fi[2 * NN + idx];
                    f[3] = fi[3 * NN + idx]; f[4] = fi[4 * NN + idx];
                    f[5] = fi[5 * NN + idx]; f[6] = fi[6 * NN + idx];
                    f[7] = fi[7 * NN + idx]; f[8] = fi[8 * NN + idx];
                } else {
                    load_boundary_cell(f, x, idx, u_in);
                }

                float fp[9], r, ux, uy;
                mrt_collide(f, fp, R, r, ux, uy, sp[x]);

                if (st) {
                    rho[idx] = r; u_x[idx] = ux; u_y[idx] = uy;
                    disp[3 * idx] = ux; disp[3 * idx + 1] = uy; disp[3 * idx + 2] = r - 1.0f;
                    mass_acc += r;
                    const float s2 = ux * ux + uy * uy;
                    if (!(s2 <= umax2)) umax2 = s2;    // also captures NaN
                }

                if (ct == CELL_FLUID) {
                    // Branch-free push streaming
                    fo[idx] = fp[0];
                    fo[1 * NN + idx + off1] = fp[1];
                    fo[2 * NN + idx + off2] = fp[2];
                    fo[3 * NN + idx + off3] = fp[3];
                    fo[4 * NN + idx + off4] = fp[4];
                    fo[5 * NN + idx + off5] = fp[5];
                    fo[6 * NN + idx + off6] = fp[6];
                    fo[7 * NN + idx + off7] = fp[7];
                    fo[8 * NN + idx + off8] = fp[8];
                } else {
                    stream_boundary_cell(fp, x, y, idx);
                }
            }
        }

        part_mass[t] = mass_acc;
        part_umax[t] = umax2;
    }

    // Slow path: read populations, applying inlet/outlet conditions
    void load_boundary_cell(float f[9], int x, int idx, float u_in) {
        const size_t NN = (size_t)N;
        for (int i = 0; i < 9; ++i) f[i] = f_in[i * NN + idx];

        if (x == 0) {
            // Zou-He velocity inlet: unknowns 1 (E), 5 (NE), 8 (SE)
            const float r  = (f[0] + f[2] + f[4] + 2.0f * (f[3] + f[6] + f[7])) / (1.0f - u_in);
            const float ru = r * u_in;
            const float dn = 0.5f * (f[2] - f[4]);
            f[1] = f[3] + (2.0f / 3.0f) * ru;
            f[5] = f[7] + (1.0f / 6.0f) * ru - dn;
            f[8] = f[6] + (1.0f / 6.0f) * ru + dn;
        } else if (x == W - 1) {
            // Pressure outlet (Guo et al. 2002 non-equilibrium extrapolation):
            //   f_i = f_i^eq(rho = 1, u_nb) + (f_i(nb) - f_i^eq(rho_nb, u_nb))
            // Pins the outlet density so mass cannot accumulate in the tunnel.
            const int nb = idx - 1;
            if (!solid[nb]) {
                float g[9], r = 0.0f, jx = 0.0f, jy = 0.0f;
                for (int i = 0; i < 9; ++i) {
                    g[i] = f_in[i * NN + nb];
                    r += g[i]; jx += CX[i] * g[i]; jy += CY[i] * g[i];
                }
                const float ux = jx / r, uy = jy / r;
                const float usq = 1.5f * (ux * ux + uy * uy);
                for (int i = 0; i < 9; ++i) {
                    const float cu = 3.0f * (CX[i] * ux + CY[i] * uy);
                    const float shape = W9[i] * (1.0f + cu + 0.5f * cu * cu - usq);
                    f[i] = shape + (g[i] - r * shape);   // feq(1,u) + fneq(nb)
                }
            }
        }
    }

    // Slow path: push streaming with walls, open ends and Bouzidi links
    void stream_boundary_cell(const float fp[9], int x, int y, int idx) {
        const size_t NN = (size_t)N;
        f_out[idx] = fp[0];
        int k = link_start[idx];
        for (int i = 1; i < 9; ++i) {
            const int nx = x + CX[i], ny = y + CY[i];
            if (ny < 0 || ny >= H) {
                // Free-slip ceiling/floor: specular reflection
#if defined(LBM_NOSLIP_WALLS)
                if (false) {
#else
                if (nx >= 0 && nx < W) {
#endif
                    f_out[MIRROR_Y[i] * NN + (size_t)y * W + nx] = fp[i];
                } else {
                    f_out[OPP[i] * NN + idx] = fp[i];
                }
                continue;
            }
            if (nx < 0 || nx >= W) continue;   // leaves through inlet/outlet

            const int n = ny * W + nx;
            if (solid[n]) {
                // Wall link: stash post-collision values for the Bouzidi pass
                link_post[2 * k]     = fp[i];
                link_post[2 * k + 1] = fp[OPP[i]];
                ++k;
            } else {
                f_out[i * NN + n] = fp[i];
            }
        }
    }

    int W, H, N;
    int nthreads = 1;
    bool store = false;
    int display_index = 0;
    int cur_display = 0;

    std::vector<float> f_in, f_out;
    std::vector<float> display;          // 2 x interleaved (ux, uy, rho - 1)
    std::vector<uint8_t> solid, type;
    std::vector<float> q_dist;
    std::vector<int32_t> link_start;
    std::vector<Link> links;
    std::vector<float> link_post;
    std::vector<double> part_mass;
    std::vector<float> part_umax;
    std::vector<float> sponge;           // per-column extra relaxation time
#if defined(LBM_THREADS)
    ThreadPool* pool = nullptr;
#endif
};

// ===========================================================================
// extern "C" API (Wasm exports)
// ===========================================================================
static LatticeEngine* engine = nullptr;
static Relax g_relax = { 1.4f, 1.4f, 1.2f, 1.2f, 1.0f, 1.0f, 0.0f, 1.0f };

extern "C" {

// threads: worker count (ignored in single-threaded builds)
void init_engine(int width, int height, float initial_velocity_x, int threads) {
    if (!engine || engine->width() != width || engine->height() != height) {
        delete engine;
        engine = new LatticeEngine(width, height, threads);
    }
    engine->initialize(initial_velocity_x);
}

// Legacy entry point: s0..s8 + inlet velocity (s0, s3, s5 are conserved
// moments and ignored). Runs one step and stores macroscopic fields.
void step_engine(float, float s1, float s2, float, float s4,
                 float, float s6, float s7, float s8, float inlet_velocity) {
    if (!engine) return;
    const Relax R = { s1, s2, s4, s6, s7, s8, 0.0f, 1.0f / s7 };
    engine->step(R, inlet_velocity, true);
}

// Relaxation rates used by step_batch()
void set_relaxation(float s1, float s2, float s4, float s6, float s7, float s8) {
    g_relax.s1 = s1; g_relax.s2 = s2; g_relax.s4 = s4; g_relax.s6 = s6;
    g_relax.s7 = s7; g_relax.s8 = s8; g_relax.tau0 = 1.0f / s7;
}

// Smagorinsky constant C_s for the LES sub-grid model (0 disables)
void set_smagorinsky(float cs) {
    g_relax.smag = 18.0f * cs * cs;
}

// Run n steps; macros/display are stored on the last one.
// Returns 0 if healthy, 1 if the solution diverged (NaN/Inf, mass or
// velocity blow-up) so the host can reset before the state is unusable.
int step_batch(int n, float inlet_velocity) {
    if (!engine || n <= 0) return 0;
    for (int k = 0; k < n; ++k) engine->step(g_relax, inlet_velocity, k == n - 1);
    const float m = engine->mass / (float)engine->cells();
    const float u = engine->max_speed;
    if (!std::isfinite(m) || !std::isfinite(u) || m > 1.5f || m < 0.5f || u > 0.5f) return 1;
    return 0;
}

void set_boundary(uintptr_t solid_ptr, uintptr_t q_ptr) {
    if (!engine) return;
    engine->set_boundary(reinterpret_cast<const uint8_t*>(solid_ptr),
                         q_ptr ? reinterpret_cast<const float*>(q_ptr) : nullptr);
}

// Zero-copy pointers into linear memory
uintptr_t get_ux_ptr()      { return engine ? reinterpret_cast<uintptr_t>(engine->u_x.data()) : 0; }
uintptr_t get_uy_ptr()      { return engine ? reinterpret_cast<uintptr_t>(engine->u_y.data()) : 0; }
uintptr_t get_rho_ptr()     { return engine ? reinterpret_cast<uintptr_t>(engine->rho.data()) : 0; }
uintptr_t get_display_ptr() { return engine ? reinterpret_cast<uintptr_t>(engine->display_ptr()) : 0; }
uintptr_t get_solid_ptr()   { return engine ? reinterpret_cast<uintptr_t>(engine->solid_ptr()) : 0; }

float    get_force_x()    { return engine ? engine->force_x : 0.0f; }
float    get_force_y()    { return engine ? engine->force_y : 0.0f; }
float    get_mass()       { return engine ? engine->mass : 0.0f; }
float    get_max_speed()  { return engine ? engine->max_speed : 0.0f; }
int      get_width()      { return engine ? engine->width() : 0; }
int      get_height()     { return engine ? engine->height() : 0; }
int      get_num_cells()  { return engine ? engine->cells() : 0; }
int      get_threads()    { return engine ? engine->threads() : 0; }
int      get_link_count() { return engine ? engine->link_count() : 0; }
uint32_t get_steps()      { return engine ? engine->steps : 0; }

} // extern "C"
