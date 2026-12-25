/* Louvain communities of a weighted graph. clang -O3 -shared -fPIC louvain.c -o liblouvain.dylib */
#include <stdlib.h>
#include <string.h>
typedef struct { int n; long *at; int *to; double *w; } G;
static G build(int n, long m, const int *a, const int *b, const double *w) {
    G g = { n, calloc(n + 1, sizeof(long)), malloc(2 * m * sizeof(int) + 8), malloc(2 * m * sizeof(double) + 8) };
    for (long e = 0; e < m; e++) { g.at[a[e] + 1]++; if (a[e] != b[e]) g.at[b[e] + 1]++; }
    for (int i = 0; i < n; i++) g.at[i + 1] += g.at[i];
    long *p = malloc((n + 1) * sizeof(long)); memcpy(p, g.at, (n + 1) * sizeof(long));
    for (long e = 0; e < m; e++) {
        g.to[p[a[e]]] = b[e]; g.w[p[a[e]]++] = a[e] == b[e] ? 2 * w[e] : w[e];
        if (a[e] != b[e]) { g.to[p[b[e]]] = a[e]; g.w[p[b[e]]++] = w[e]; }
    }
    free(p); return g;
}
/* out: community of each node. gamma: resolution. Nodes are visited in index order, so it is deterministic. */
void louvain(int n, long m, const int *a0, const int *b0, const double *w0, double gamma, int *out) {
    for (int i = 0; i < n; i++) out[i] = i;
    int *a = malloc(m * sizeof(int) + 8), *b = malloc(m * sizeof(int) + 8); double *w = malloc(m * sizeof(double) + 8);
    memcpy(a, a0, m * sizeof(int)); memcpy(b, b0, m * sizeof(int)); memcpy(w, w0, m * sizeof(double));
    int k = n;
    for (int level = 0; level < 20 && m; level++) {
        G g = build(k, m, a, b, w);
        double *deg = calloc(k, sizeof(double)), *tot = calloc(k, sizeof(double)), *link = calloc(k, sizeof(double)), all = 0;
        int *c = malloc(k * sizeof(int)), *seen = malloc(k * sizeof(int)), moved_any = 0;
        for (int i = 0; i < k; i++) { c[i] = i; for (long e = g.at[i]; e < g.at[i + 1]; e++) deg[i] += g.w[e]; tot[i] = deg[i]; all += deg[i]; }
        for (int pass = 0; pass < 50; pass++) {
            int moved = 0;
            for (int i = 0; i < k; i++) {
                int ns = 0, home = c[i], best = home;
                for (long e = g.at[i]; e < g.at[i + 1]; e++) if (g.to[e] != i) { int d = c[g.to[e]]; if (link[d] == 0) seen[ns++] = d; link[d] += g.w[e]; }
                tot[home] -= deg[i];
                double top = link[home] - gamma * deg[i] * tot[home] / all;
                for (int s = 0; s < ns; s++) { double v = link[seen[s]] - gamma * deg[i] * tot[seen[s]] / all; if (v > top + 1e-12) { top = v; best = seen[s]; } }
                for (int s = 0; s < ns; s++) link[seen[s]] = 0;
                tot[best] += deg[i]; c[i] = best; if (best != home) { moved++; moved_any = 1; }
            }
            if (moved * 1000 <= k) break;
        }
        int *id = malloc(k * sizeof(int)), next = 0; for (int i = 0; i < k; i++) id[i] = -1;
        for (int i = 0; i < k; i++) { if (id[c[i]] < 0) id[c[i]] = next++; c[i] = id[c[i]]; }
        for (int i = 0; i < n; i++) out[i] = c[out[i]];
        /* merge parallel edges through a sort-free bucket pass */
        long *head = malloc(next * sizeof(long)), *nx = malloc(m * sizeof(long) + 8); for (int i = 0; i < next; i++) head[i] = -1;
        for (long e = 0; e < m; e++) { int x = c[a[e]], y = c[b[e]]; if (x > y) { int t = x; x = y; y = t; } a[e] = x; b[e] = y; nx[e] = head[x]; head[x] = e; }
        int *na = malloc(m * sizeof(int) + 8), *nb = malloc(m * sizeof(int) + 8); double *nw = malloc(m * sizeof(double) + 8), *acc = calloc(next, sizeof(double)); long nm = 0;
        for (int x = 0; x < next; x++) { int ns = 0; for (long e = head[x]; e >= 0; e = nx[e]) { if (acc[b[e]] == 0) seen[ns++] = b[e]; acc[b[e]] += w[e]; }
            for (int s = 0; s < ns; s++) { na[nm] = x; nb[nm] = seen[s]; nw[nm++] = acc[seen[s]]; acc[seen[s]] = 0; } }
        free(a); free(b); free(w); a = na; b = nb; w = nw; m = nm;
        free(head); free(nx); free(acc); free(id); free(c); free(seen); free(deg); free(tot); free(link); free(g.at); free(g.to); free(g.w);
        int same = next == k; k = next; if (!moved_any || same) break;
    }
    free(a); free(b); free(w);
}
/* The best path through n windows and K groups: sum of fits, less `cost` for each change of group. */
void smooth(int n, int K, const double *fit, double cost, int *path) {
    double *c = calloc(K, sizeof(double)); int *back = malloc((size_t)n * K * sizeof(int));
    for (int i = 0; i < n; i++) {
        int best = 0; for (int k = 1; k < K; k++) if (c[k] > c[best]) best = k;
        double top = c[best];
        for (int k = 0; k < K; k++) { int stay = c[k] >= top - cost; back[(size_t)i * K + k] = stay ? k : best; c[k] = (stay ? c[k] : top - cost) + fit[(size_t)i * K + k]; }
    }
    int best = 0; for (int k = 1; k < K; k++) if (c[k] > c[best]) best = k;
    for (int i = n - 1; i >= 0; i--) { path[i] = best; best = back[(size_t)i * K + best]; }
    free(c); free(back);
}
