// ===========================================================================
// Native verification suite for phase2_cpp/engine.cpp
//   ./tests/run_tests.sh   (builds with -DLBM_THREADS and runs everything)
// ===========================================================================
#include "../phase2_cpp/engine.cpp"

#include <chrono>
#include <cstdio>
#include <random>
#include <string>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (cond) { std::printf("  PASS  "); } else { std::printf("  FAIL  "); ++g_fail; } \
                              std::printf(__VA_ARGS__); std::printf("\n"); } while (0)

// Reference MRT collision with explicit 9x9 matrices in double precision
static void reference_collide(const double f[9], double out[9], const double S[9]) {
    static const double M[9][9] = {
        { 1,  1,  1,  1,  1,  1,  1,  1,  1},
        {-4, -1, -1, -1, -1,  2,  2,  2,  2},
        { 4, -2, -2, -2, -2,  1,  1,  1,  1},
        { 0,  1,  0, -1,  0,  1, -1, -1,  1},
        { 0, -2,  0,  2,  0,  1, -1, -1,  1},
        { 0,  0,  1,  0, -1,  1,  1, -1, -1},
        { 0,  0, -2,  0,  2,  1,  1, -1, -1},
        { 0,  1, -1,  1, -1,  0,  0,  0,  0},
        { 0,  0,  0,  0,  0,  1, -1,  1, -1}};
    // M has orthogonal rows: M^-1 = M^T diag(1 / |row|^2)
    double norm[9];
    for (int r = 0; r < 9; ++r) { norm[r] = 0; for (int c = 0; c < 9; ++c) norm[r] += M[r][c] * M[r][c]; }

    double rho = 0, jx = 0, jy = 0;
    for (int i = 0; i < 9; ++i) { rho += f[i]; jx += CX[i] * f[i]; jy += CY[i] * f[i]; }
    const double ux = jx / rho, uy = jy / rho, usq = ux * ux + uy * uy;
    double feq[9];
    for (int i = 0; i < 9; ++i) {
        const double cu = CX[i] * ux + CY[i] * uy;
        feq[i] = W9[i] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * usq);
    }
    double ms[9];
    for (int r = 0; r < 9; ++r) {
        double m = 0, meq = 0;
        for (int c = 0; c < 9; ++c) { m += M[r][c] * f[c]; meq += M[r][c] * feq[c]; }
        ms[r] = m - S[r] * (m - meq);
    }
    for (int c = 0; c < 9; ++c) {
        out[c] = 0;
        for (int r = 0; r < 9; ++r) out[c] += M[r][c] * ms[r] / norm[r];
    }
}

static void test_collision() {
    std::printf("[1] Unrolled MRT collision vs. 9x9 matrix reference\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> d(-0.1, 0.1);
    const double S[9] = {0, 1.4, 1.4, 0, 1.2, 0, 1.2, 1.7, 1.7};
    const Relax R = {1.4f, 1.4f, 1.2f, 1.2f, 1.7f, 1.7f, 0.0f, 1.0f / 1.7f};
    double worst = 0;
    for (int trial = 0; trial < 10000; ++trial) {
        const double ux = d(rng), uy = d(rng), rho = 1.0 + d(rng);
        double fd[9]; float ff[9];
        for (int i = 0; i < 9; ++i) {
            const double cu = CX[i] * ux + CY[i] * uy;
            fd[i] = W9[i] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * (ux * ux + uy * uy));
            fd[i] *= 1.0 + 0.3 * d(rng);   // non-equilibrium perturbation
            ff[i] = (float)fd[i];
            fd[i] = ff[i];                 // compare on identical inputs
        }
        double ref[9]; float out[9], r, u, v;
        reference_collide(fd, ref, S);
        mrt_collide(ff, out, R, r, u, v);
        for (int i = 0; i < 9; ++i) worst = std::max(worst, std::fabs(ref[i] - out[i]));
    }
    CHECK(worst < 2e-6, "max |f_unrolled - f_reference| = %.2e", worst);
}

static std::vector<uint8_t> cylinder_mask(int W, int H, double cx, double cy, double r) {
    std::vector<uint8_t> s(W * H, 0);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r) s[y * W + x] = 1;
    return s;
}

// Exact Bouzidi q for a circle (same convention as public/geometry.js)
static std::vector<float> cylinder_q(int W, int H, const std::vector<uint8_t>& s,
                                     double cx, double cy, double r) {
    std::vector<float> q(9 * (size_t)W * H, -1.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            if (s[y * W + x]) continue;
            for (int i = 1; i < 9; ++i) {
                const int nx = x + CX[i], ny = y + CY[i];
                if (nx < 0 || nx >= W || ny < 0 || ny >= H || !s[ny * W + nx]) continue;
                const double ox = x - cx, oy = y - cy;
                const double a = CX[i] * CX[i] + CY[i] * CY[i];
                const double b = 2 * (ox * CX[i] + oy * CY[i]);
                const double c = ox * ox + oy * oy - r * r;
                const double t = (-b - std::sqrt(std::max(0.0, b * b - 4 * a * c))) / (2 * a);
                q[(size_t)i * W * H + y * W + x] = (float)std::min(std::max(t, 1e-3), 1.0);
            }
        }
    return q;
}

static void test_uniform_flow() {
    std::printf("[2] Empty tunnel preserves uniform free stream\n");
    const int W = 256, H = 96;
    LatticeEngine e(W, H, 1);
    e.initialize(0.08f);
    const Relax R = {1.4f, 1.4f, 1.2f, 1.2f, 1.6f, 1.6f, 0.0f, 1.0f / 1.6f};
    for (int k = 0; k < 2000; ++k) e.step(R, 0.08f, k == 1999);
    double err = 0;
    for (int i = 0; i < W * H; ++i) err = std::max(err, (double)std::fabs(e.u_x[i] - 0.08f) + std::fabs(e.u_y[i]));
    CHECK(err < 1e-4, "max velocity deviation after 2000 steps = %.2e", err);

    // Mass must not accumulate with a body in the tunnel (pressure outlet)
    const int W2 = 400, H2 = 160;
    auto s2 = cylinder_mask(W2, H2, 100, 80.3, 12);
    LatticeEngine b(W2, H2, 1);
    b.set_boundary(s2.data(), nullptr);
    b.initialize(0.0f);
    const Relax R2 = {1.4f, 1.4f, 1.2f, 1.2f, 1.8f, 1.8f, 0.0f, 1.0f / 1.8f};
    for (int k = 0; k < 12000; ++k) b.step(R2, 0.08f * std::min(1.0f, k / 1500.0f), k == 11999);
    double m = 0; int fluid = 0;
    for (int i = 0; i < W2 * H2; ++i) if (!s2[i]) { m += b.rho[i]; ++fluid; }
    m /= fluid;
    CHECK(std::fabs(m - 1.0) < 0.01, "mean density with body after 12000 steps = %.4f (pressure outlet)", m);
}

static void test_thread_determinism() {
    std::printf("[3] Multi-threaded sweep is bitwise identical to serial\n");
#if defined(LBM_THREADS)
    const int W = 300, H = 120;
    auto s = cylinder_mask(W, H, 70, 60, 12);
    auto q = cylinder_q(W, H, s, 70, 60, 12);
    LatticeEngine a(W, H, 1), b(W, H, 4);
    a.set_boundary(s.data(), q.data()); b.set_boundary(s.data(), q.data());
    a.initialize(0.1f); b.initialize(0.1f);
    const Relax R = {1.4f, 1.4f, 1.2f, 1.2f, 1.8f, 1.8f, 0.0f, 1.0f / 1.8f};
    for (int k = 0; k < 500; ++k) { a.step(R, 0.1f, k == 499); b.step(R, 0.1f, k == 499); }
    int diff = 0;
    for (int i = 0; i < W * H; ++i) diff += (a.u_x[i] != b.u_x[i]) || (a.u_y[i] != b.u_y[i]);
    CHECK(diff == 0 && a.force_x == b.force_x, "differing cells: %d, Fx %g vs %g", diff, a.force_x, b.force_x);
#else
    std::printf("  SKIP  (built without LBM_THREADS)\n");
#endif
}

// Cylinder at Re = 100: Von Karman street, Strouhal number and drag
static void test_strouhal() {
    std::printf("[4] Cylinder Re=100: vortex shedding (Strouhal) and drag\n");
    const int W = 600, H = 240;
    const double r = 12, D = 2 * r, cx = 120, cy = H / 2 + 0.3;   // slight offset triggers shedding
    const float U = 0.06f;
    const double nu = U * D / 100.0;
    const float s_nu = (float)(1.0 / (3 * nu + 0.5));
    auto s = cylinder_mask(W, H, cx, cy, r);
    auto q = cylinder_q(W, H, s, cx, cy, r);

    LatticeEngine e(W, H, 4);
    e.set_boundary(s.data(), q.data());
    e.initialize(U);
    const Relax R = {1.4f, 1.4f, 1.2f, 1.2f, s_nu, s_nu, 0.0f, 1.0f / s_nu};

    const int T = 60000, start = 30000;
    std::vector<double> lift; double drag_sum = 0;
    bool finite = true;
    for (int k = 0; k < T; ++k) {
        e.step(R, U, (k % 1000) == 999);
        if (!std::isfinite(e.force_x)) { finite = false; break; }
        if (k >= start) { lift.push_back(e.force_y); drag_sum += e.force_x; }
    }
    CHECK(finite, "solution stayed finite for %d steps", T);
    if (!finite) return;

    // Shedding frequency = peak of the lift spectrum (zero-crossing counts
    // are fooled by harmonics and acoustic waves in the weakly compressible LBM)
    const int n = (int)lift.size();
    double mean = 0; for (double v : lift) mean += v; mean /= n;
    double best = 0, f_peak = 0;
    for (double fr = 2.0 / n; fr < 0.01; fr += 0.25 / n) {
        double re = 0, im = 0;
        for (int k = 0; k < n; k += 4) {
            re += (lift[k] - mean) * std::cos(2 * M_PI * fr * k);
            im += (lift[k] - mean) * std::sin(2 * M_PI * fr * k);
        }
        if (re * re + im * im > best) { best = re * re + im * im; f_peak = fr; }
    }
    const double St = f_peak * D / U;
    const double Fd = drag_sum / lift.size();
    const double Cd = 2 * Fd / (U * U * D);
    // Literature (unconfined, Re=100): St ~ 0.164-0.167, Cd ~ 1.33-1.40.
    // Blockage D/H = 0.1 raises both by a few percent.
    CHECK(St > 0.15 && St < 0.20, "Strouhal number St = %.4f (expected ~0.165-0.18)", St);
    CHECK(Cd > 1.2 && Cd < 1.65, "mean drag coefficient Cd = %.3f (expected ~1.35-1.5)", Cd);
}

static void test_divergence_guard() {
    std::printf("[5] Divergence detection flags unstable parameters\n");
    auto s = cylinder_mask(256, 96, 60, 48, 10);
    init_engine(256, 96, 0.3f, 1);
    set_boundary((uintptr_t)s.data(), 0);
    init_engine(256, 96, 0.3f, 1);
    set_relaxation(1.4f, 1.4f, 1.2f, 1.2f, 1.999f, 1.999f);
    int status = 0;
    for (int k = 0; k < 400 && status == 0; ++k) status = step_batch(20, 0.3f);
    CHECK(status == 1, "step_batch returned %d for Ma~0.5, tau~0.5", status);

    init_engine(256, 96, 0.05f, 1);
    set_relaxation(1.4f, 1.4f, 1.2f, 1.2f, 1.6f, 1.6f);
    status = 0;
    for (int k = 0; k < 100 && status == 0; ++k) status = step_batch(20, 0.05f);
    CHECK(status == 0, "step_batch healthy for safe parameters (status %d)", status);
}

// Smagorinsky LES keeps an under-resolved high-Re wake finite
static void test_les_stability() {
    std::printf("[6] Smagorinsky LES: Re~6700 cylinder wake stays bounded\n");
    const int W = 512, H = 256;
    const double r = 20, cx = 120, cy = H / 2 + 0.3;
    const float U = 0.05f, nu = 0.0003f;
    auto s = cylinder_mask(W, H, cx, cy, r);
    auto q = cylinder_q(W, H, s, cx, cy, r);
    LatticeEngine e(W, H, 4);
    e.set_boundary(s.data(), q.data());
    e.initialize(0.0f);
    const float sn = 1.0f / (3.0f * nu + 0.5f);
    const Relax R = {1.4f, 1.4f, 1.2f, 1.2f, sn, sn, 18.0f * 0.12f * 0.12f, 1.0f / sn};
    bool ok = true; float umax = 0;
    for (int k = 0; k < 15000 && ok; ++k) {
        const float Uk = U * std::min(1.0f, k / 2000.0f);   // soft start
        e.step(R, Uk, (k % 250) == 249);
        if ((k % 250) == 249) { umax = std::max(umax, e.max_speed); ok = std::isfinite(e.max_speed) && e.max_speed < 0.4f; }
    }
    CHECK(ok, "15000 steps, peak |u| = %.3f (%.1f x U)", umax, umax / U);
}

static void bench(int threads) {
    const int W = 1024, H = 512;
    LatticeEngine e(W, H, threads);
    auto s = cylinder_mask(W, H, 256, 256, 40);
    auto q = cylinder_q(W, H, s, 256, 256, 40);
    e.set_boundary(s.data(), q.data());
    e.initialize(0.06f);
    const Relax R = {1.4f, 1.4f, 1.2f, 1.2f, 1.9f, 1.9f, 0.0f, 1.0f / 1.9f};
    for (int k = 0; k < 20; ++k) e.step(R, 0.06f, false);
    const int N = 300;
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < N; ++k) e.step(R, 0.06f, (k % 10) == 9);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  BENCH 1024x512, %d thread(s): %.0f steps/s, %.0f MLUPS\n",
                e.threads(), N / dt, N * (double)W * H / dt / 1e6);
}

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    test_collision();
    test_uniform_flow();
    test_thread_determinism();
    if (!quick) test_strouhal();
    test_divergence_guard();
    if (!quick) test_les_stability();
    std::printf("[7] Throughput\n");
    bench(1);
#if defined(LBM_THREADS)
    bench(4);
#endif
    std::printf("\n%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL TESTS PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
