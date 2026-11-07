/* mkproof: turn a finished Concorde run (made with -Y, see tools/patches/concorde-saveproof.patch)
   into a certificate in the pla85900 ".allproof" format, checked by bbcheck (Applegate et al., ORL 2009).

   usage: mkproof [-o out.allproof] [-q] NAME      (run in the Concorde directory: NAME.mas, NAME.res,
                                                    NAME.000 root and the NAME.<id> leaf files)
   Work units: an open leaf X of NAME.res with a finished run in units/X/ (concorde -M NAME.mas -S X's
   problem file -Y, see docs/proofs.md) is replaced by that run's subtree. Open leaves left over are
   written without a dual: a partial certificate that only bbcheck -p accepts.

   Certificate = Concorde's node order (the .mas permutation, i.e. the -t tour: its length is the
   value proved optimal), all cuts of the root and leaf LPs (deduplicated), the search tree with the
   branch of every inner node, and the exact (32.32 fixed point) dual of the root and of every leaf.
   Concorde branches on an edge with a bound (x_e = 0 / 1); bbcheck uses the row x(delta({u,v})) >= 4 /
   <= 2. The leaf dual is moved over exactly: with a = reduced cost of e, the row gets Y = -a/2 and
   y_u, y_v get -Y, which keeps every other reduced cost and gives the bound Concorde's bound term
   (x_e = 0: drops a < 0; x_e = 1: adds a > 0). Each cut is classified with bbcheck's own templates
   (subtour, comb, star, bipartition); the rest are marked for Held-Karp (bbcheck -h). */

#include "machdefs.h"
#include <sys/stat.h>
#include "util.h"
#include "tsp.h"
#include "bigguy.h"
#include "bbproof.h"

#define BB_DONE_STATUS 5          /* bcontrol.c BB_DONE */

typedef struct node {
    int status, id, c[2], ntent, parent, depth, side, child[2], hdepth, *gmap;
    CCtsp_branchobj *hist, *br;
    CCtsp_bigdual *dual;
    CCtsp_lpcuts cuts;
    int loaded, open;             /* loaded: has an exact dual to write; open: unsolved leaf (no unit) */
    char *pref;                   /* problem-file prefix: NAME or units/<id>/NAME */
} node;

typedef struct gcut { CCtsp_lpcuts *src; int i, keylen, *key, cls, hk; char *proof; } gcut;  /* proof: sub-proof file */

static node *T = NULL; static int tcount = 0, tspace = 0;
static gcut *G = NULL; static int gcount = 0, gspace = 0;
static int *htab = NULL, hsize = 0;
static int verbose = 0, rootonly = 0;
static char *tdir = NULL, *sdir = NULL;  /* -T: write each Held-Karp cut's atom TSP; -S: embed sub-proofs from there */
static int bodyonly = 0, keepall = 0;  /* -K: keep cuts that are 0 in every dual */               /* -b: sub-proof body (no cut list); every cut must have a template class */
static int nsub = 0;  /* -r: negative control, write the root alone as the tree */                /* -v: list the Held-Karp cuts */
static int nclamp = 0, nunflag = 0;   /* nunflag: branch rows without the branch flag */                 /* wrong-sign cut duals set to 0 */
static int silent = 0, tamper = 0, *skip = NULL, nskip = 0;   /* -O k: debug, write tree node k open */     /* -x: negative control, a wrong-sign dual in leaf 1 */
static char *name = NULL;
static int nunits = 0, NC = 0;          /* NC: node count, for has_dual */

static int read_line (FILE *f, node *n, int *ch)
{
    double lb, ct;
    if (fscanf (f, "%d%d%d%d%d%lf%lf", &n->status, &n->id, &ch[0], &ch[1], &n->ntent, &lb, &ct) != 7) {
        fprintf (stderr, "bad restart file\n"); return 1;
    }
    if (n->ntent) { fprintf (stderr, "tentative nodes in tree: run not finished\n"); return 1; }
    return 0;
}

static int has_dual (char *pref, int id)
{
    CCtsp_PROB_FILE *p;
    CCtsp_bigdual *d = NULL;
    char fn[1100];
    int r = 0;
    sprintf (fn, "%s.%03d", pref, id);
    if (access (fn, R_OK) || !(p = CCtsp_prob_read (pref, id))) return 0;
    if (!CCtsp_prob_getexactdual (p, NC, &d, 1) && d) { r = 1; CCtsp_free_bigdual (&d); }
    CCtsp_prob_rclose (p);
    return r;
}

/* preorder parse of a restart file; an open leaf X with a finished unit run in units/X/ is replaced
   by that run's tree (its root is X itself: the unit started from X's problem file) */
static int parse_tree (FILE *f, int parent, int depth, char *pref)
{
    int k = tcount, i, ch[2], id;
    char buf[1024], lab[256];
    FILE *u = NULL;
    double ub, z;
    int nc, bb;
    if (tcount == tspace) {
        tspace = 2 * tspace + 16;
        T = (node *) realloc (T, tspace * sizeof (node));
        if (!T) return -1;
    }
    memset (&T[tcount++], 0, sizeof (node));
    if (read_line (f, &T[k], ch)) return -1;
    id = T[k].id;
    if (ch[0] == -1 && ch[1] == -1 && T[k].status != BB_DONE_STATUS) {
        sprintf (buf, "units/%d/%s.res", id, name);
        if ((u = fopen (buf, "r")) != NULL) {
            sprintf (buf, "units/%d/%s", id, name); pref = strdup (buf);
            if (fscanf (u, "%255s%d%lf%d%lf", lab, &nc, &ub, &bb, &z) != 5 || read_line (u, &T[k], ch)) return -1;
            if (T[k].id != id) { fprintf (stderr, "unit %d: run root is node %d\n", id, T[k].id); return -1; }
            f = u; nunits++;
        } else {          /* a finished unit (-o NAME.opt) pruned at its start node leaves only a leaf file */
            sprintf (buf, "units/%d/%s.opt", id, name);
            if (!access (buf, R_OK) && (sprintf (buf, "units/%d/%s", id, name), has_dual (buf, id))) { T[k].pref = pref = strdup (buf); T[k].status = BB_DONE_STATUS; nunits++; }
        }
    }
    T[k].c[0] = ch[0]; T[k].c[1] = ch[1]; T[k].parent = parent; T[k].depth = depth;
    T[k].child[0] = T[k].child[1] = -1; T[k].side = -1; T[k].pref = pref;
    for (i = 0; i < 2; i++) {
        if (ch[i] != -1) {
            int c = parse_tree (f, k, depth + 1, pref);
            if (c < 0) return -1;
            T[k].child[i] = c;
        }
    }
    if (u) fclose (u);
    return k;
}

static int load_node (node *n, int ncount)
{
    CCtsp_PROB_FILE *p = CCtsp_prob_read (n->pref, n->id);
    int nc = ncount, inf = 0, rval = 0;
    if (!p) { fprintf (stderr, "cannot read problem file %s.%03d\n", n->pref, n->id); return 1; }
    if (n->open) {                       /* only the branch history is needed */
        rval = CCtsp_prob_gethistory (p, &n->hdepth, &n->hist, 1); CCcheck_rval (rval, "prob_gethistory");
        if (n->hdepth != n->depth) { fprintf (stderr, "open file %d: history depth %d, tree depth %d\n", n->id, n->hdepth, n->depth); rval = 1; }
        goto CLEANUP;
    }
    CCtsp_init_tsp_lpcuts_struct (&n->cuts);
    rval = CCtsp_init_cliquehash (&n->cuts, 2 * ncount); CCcheck_rval (rval, "init_cliquehash");
    rval = CCtsp_init_dominohash (&n->cuts, 2 * ncount); CCcheck_rval (rval, "init_dominohash");
    rval = CCtsp_prob_getcuts (p, &nc, &n->cuts, 1); CCcheck_rval (rval, "prob_getcuts");
    rval = CCtsp_prob_getexactdual (p, ncount, &n->dual, 1);
    if (rval || !n->dual) { fprintf (stderr, "node %d (file %d): no exact dual\n", (int) (n - T), n->id); rval = 1; goto CLEANUP; }
    rval = CCtsp_prob_gethistory (p, &n->hdepth, &n->hist, 1); CCcheck_rval (rval, "prob_gethistory");
    CCtsp_prob_getinfeasible (p, &inf);
    if (inf) { fprintf (stderr, "node file %d is an infeasible-LP leaf (Farkas dual): not supported\n", n->id); rval = 1; goto CLEANUP; }
    if (n->hdepth != n->depth) { fprintf (stderr, "file %d: history depth %d, tree depth %d\n", n->id, n->hdepth, n->depth); rval = 1; goto CLEANUP; }
    if (n->dual->cutcount != n->cuts.cutcount) { fprintf (stderr, "file %d: dual/cut count mismatch\n", n->id); rval = 1; goto CLEANUP; }
    n->loaded = 1;
    if (!silent) {
        CCbigguy lb;
        if (!CCtsp_prob_getexactlb (p, &lb))
            printf ("node %d: %s.%03d depth %d, exact bound in file %.6f\n", (int) (n - T), n->pref, n->id, n->depth,
                    CCbigguy_bigguytod (lb));
    }
CLEANUP:
    CCtsp_prob_rclose (p);
    return rval;
}

static int cutkey (CCtsp_lpcuts *cs, int i, int **pkey)
{
    CCtsp_lpcut *c = &cs->cuts[i];
    int j, s, len = 4, *key, k = 0;
    for (j = 0; j < c->cliquecount; j++) len += 1 + 2 * cs->cliques[c->cliques[j]].segcount;
    key = (int *) malloc (len * sizeof (int));
    key[k++] = c->rhs; key[k++] = c->sense; key[k++] = c->cliquecount; key[k++] = c->dominocount;
    for (j = 0; j < c->cliquecount; j++) {
        CCtsp_lpclique *q = &cs->cliques[c->cliques[j]];
        key[k++] = q->segcount;
        for (s = 0; s < q->segcount; s++) { key[k++] = q->nodes[s].lo; key[k++] = q->nodes[s].hi; }
    }
    *pkey = key;
    return len;
}

static unsigned int hashkey (int *key, int len)
{
    unsigned int h = 2166136261u; int i;
    for (i = 0; i < len; i++) { h ^= (unsigned int) key[i]; h *= 16777619u; }
    return h;
}

static int add_cut (CCtsp_lpcuts *cs, int i)
{
    int *key, len = cutkey (cs, i, &key), j;
    unsigned int h = hashkey (key, len);
    if (cs->cuts[i].dominocount) {
        fprintf (stderr, "domino-parity cuts are not supported\n"); exit (1);
    }
    if (2 * gcount + 2 > hsize) {           /* grow + rehash */
        int ns = hsize ? 2 * hsize : 1 << 16, *nt = (int *) malloc (ns * sizeof (int));
        for (j = 0; j < ns; j++) nt[j] = -1;
        for (j = 0; j < gcount; j++) {
            unsigned int p = hashkey (G[j].key, G[j].keylen) & (ns - 1);
            while (nt[p] != -1) p = (p + 1) & (ns - 1);
            nt[p] = j;
        }
        free (htab); htab = nt; hsize = ns;
    }
    for (j = h & (hsize - 1); htab[j] != -1; j = (j + 1) & (hsize - 1)) {
        gcut *g = &G[htab[j]];
        if (g->keylen == len && !memcmp (g->key, key, len * sizeof (int))) { free (key); return htab[j]; }
    }
    if (gcount == gspace) { gspace = 2 * gspace + 1024; G = (gcut *) realloc (G, gspace * sizeof (gcut)); }
    G[gcount].src = cs; G[gcount].i = i; G[gcount].key = key; G[gcount].keylen = len;
    G[gcount].cls = BB_NOCLASS; G[gcount].hk = 0;
    htab[j] = gcount;
    return gcount++;
}

static int first_leaf (int k)
{
    while (T[k].child[0] != -1 || T[k].child[1] != -1) k = (T[k].child[0] != -1) ? T[k].child[0] : T[k].child[1];
    return k;
}

static int same_clique (CCtsp_lpclique *a, CCtsp_lpclique *b)
{
    int s;
    if (a->segcount != b->segcount) return 0;
    for (s = 0; s < a->segcount; s++)
        if (a->nodes[s].lo != b->nodes[s].lo || a->nodes[s].hi != b->nodes[s].hi) return 0;
    return 1;
}

static int same_branch (CCtsp_branchobj *a, CCtsp_branchobj *b)
{
    if (a->ends[0] != -1 || b->ends[0] != -1)
        return a->ends[0] == b->ends[0] && a->ends[1] == b->ends[1];
    return a->clique && b->clique && same_clique (a->clique, b->clique);
}

static int branch_side (CCtsp_branchobj *b)
{
    if (b->ends[0] != -1) return b->rhs ? 1 : 0;
    return b->sense == 'L' ? 0 : 1;
}

static int in_clique (CCtsp_lpclique *q, int v)
{
    int s;
    for (s = 0; s < q->segcount; s++) if (v >= q->nodes[s].lo && v <= q->nodes[s].hi) return 1;
    return 0;
}

static long long b2ll (CCbigguy x)
{
    return (long long) (((unsigned long long) x.ihi << 48) | ((unsigned long long) x.ilo << 32) |
                        ((unsigned long long) x.fhi << 16) | (unsigned long long) x.flo);
}

static CCbigguy ll2b (long long v)
{
    CCbigguy x; unsigned long long u = (unsigned long long) v;
    x.ihi = (unsigned short) (u >> 48); x.ilo = (unsigned short) (u >> 32);
    x.fhi = (unsigned short) (u >> 16); x.flo = (unsigned short) u;
    return x;
}

/* exact reduced cost of edge (u,v) under node n's own LP dual (node duals ypi with mods folded in) */
static CCbigguy reduced_cost (node *n, CCbigguy *ypi, int u, int v, CCdatagroup *dat)
{
    CCbigguy a = CCbigguy_itobigguy (CCutil_dat_edgelen (u, v, dat));
    int i, j, coef;
    CCbigguy_sub (&a, ypi[u]);
    CCbigguy_sub (&a, ypi[v]);
    for (i = 0; i < n->cuts.cutcount; i++) {
        CCtsp_lpcut *c = &n->cuts.cuts[i];
        if (CCbigguy_cmp (n->dual->cut_pi[i], CCbigguy_ZERO) == 0) continue;
        for (coef = 0, j = 0; j < c->cliquecount; j++) {
            CCtsp_lpclique *q = &n->cuts.cliques[c->cliques[j]];
            if (in_clique (q, u) != in_clique (q, v)) coef++;
        }
        if (coef) CCbigguy_addmult (&a, n->dual->cut_pi[i], -coef);
    }
    return a;
}

/* dual of node n over the certificate rows: G global cuts, then one branch row per depth.
   A Concorde cut may carry mods (row + sum m_v x(delta(v)), rhs + 2 sum m_v): with x(delta(v)) = 2
   that is the plain cut plus m_v times degree row v, so its dual moves to y_v += pi m_v. */
/* depth index of the clique branch in n's history that row i is (the row may have lost its branch flag:
   seen on uy734 and jv, x(d(C)) <= 2 with node mods); -1 if none */
static int hist_branch (node *n, int i)
{
    CCtsp_lpcut *c = &n->cuts.cuts[i];
    int k;
    if (c->cliquecount != 1) return -1;
    for (k = 0; k < n->depth; k++) {
        CCtsp_branchobj *b = &n->hist[k];
        if (b->ends[0] == -1 && c->sense == b->sense && c->rhs == b->rhs &&
            same_clique (&n->cuts.cliques[c->cliques[0]], b->clique)) return k;
    }
    return -1;
}

/* drop the cuts whose dual is 0 (or of the wrong sign, which build_dual zeroes) in every written node: they add
   nothing to any bound, and each unclassified one would cost a Held-Karp check */
static void drop_unused (void)
{
    char *used = (char *) calloc (gcount ? gcount : 1, 1);
    int *ni = (int *) malloc ((gcount ? gcount : 1) * sizeof (int));
    int k, i, g, m = 0;
    for (k = 0; k < tcount; k++) {
        node *n = &T[k];
        if (!n->loaded) continue;
        for (i = 0; i < n->cuts.cutcount; i++) {
            int sg = CCbigguy_cmp (n->dual->cut_pi[i], CCbigguy_ZERO);
            char se = n->cuts.cuts[i].sense;
            if (n->gmap[i] >= 0 && ((se == 'G' && sg > 0) || (se == 'L' && sg < 0))) used[n->gmap[i]] = 1;
        }
    }
    for (g = 0; g < gcount; g++) {
        ni[g] = used[g] ? m : -2;
        if (used[g]) G[m++] = G[g];
    }
    for (k = 0; k < tcount; k++)
        if (T[k].loaded)
            for (i = 0; i < T[k].cuts.cutcount; i++) if (T[k].gmap[i] >= 0) T[k].gmap[i] = ni[T[k].gmap[i]];
    printf ("%d of %d distinct cuts have a nonzero dual somewhere; the rest are left out\n", m, gcount);
    gcount = m;
    free (used); free (ni);
}

static int build_dual (node *n, int ncount, CCdatagroup *dat, CCbigguy **pnode, CCbigguy **pcut)
{
    int i, k, rows = gcount + n->depth;
    CCbigguy *ypi = (CCbigguy *) malloc (ncount * sizeof (CCbigguy));
    CCbigguy *cpi = (CCbigguy *) malloc ((rows ? rows : 1) * sizeof (CCbigguy));
    long long *rc = (long long *) malloc ((n->depth + 1) * sizeof (long long));
    for (i = 0; i < ncount; i++) ypi[i] = n->dual->node_pi[i];
    for (i = 0; i < rows; i++) cpi[i] = CCbigguy_ZERO;
    for (i = 0; i < n->cuts.cutcount; i++) {
        CCtsp_lpcut *c = &n->cuts.cuts[i];
        CCbigguy pi = n->dual->cut_pi[i];
        int s = CCbigguy_cmp (pi, CCbigguy_ZERO);
        if ((c->sense == 'G' && s < 0) || (c->sense == 'L' && s > 0)) {
            pi = CCbigguy_ZERO; nclamp++;     /* LP noise (seen: -2^-32 on a >= row); Concorde prices it as is */
        }
        if (n->gmap[i] == -2) continue;       /* a cut dropped by drop_unused: its dual is 0 here */
        if (n->gmap[i] == -1) {
            k = hist_branch (n, i);
            if (k < 0) { fprintf (stderr, "file %d: branch row %d not in history\n", n->id, i); return 1; }
            CCbigguy_add (&cpi[gcount + k], pi);
        } else {
            CCbigguy_add (&cpi[n->gmap[i]], pi);
        }
        for (k = 0; k < c->modcount; k++)
            CCbigguy_addmult (&ypi[c->mods[k].node], pi, ((int) c->mods[k].mult) - 128);
    }
    for (k = 0; k < n->depth; k++)          /* reduced costs first: each shift below nets 0 elsewhere */
        if (n->hist[k].ends[0] != -1)
            rc[k] = b2ll (reduced_cost (n, ypi, n->hist[k].ends[0], n->hist[k].ends[1], dat));
    for (k = 0; k < n->depth; k++) {
        CCtsp_branchobj *b = &n->hist[k];
        CCbigguy y;
        long long a = rc[k];
        if (b->ends[0] == -1) continue;
        if (b->rhs == 0 && a < 0) {
            y = ll2b ((-a + 1) / 2);                 /* row >= 4 gets y >= -a/2, y_u,y_v -= y */
        } else if (b->rhs == 1 && a > 0) {
            y = ll2b (-(a / 2));                     /* row <= 2 gets -a/2 (rounded toward 0) */
        } else continue;
        cpi[gcount + k] = y;
        CCbigguy_sub (&ypi[b->ends[0]], y);
        CCbigguy_sub (&ypi[b->ends[1]], y);
    }
    free (rc);
    *pnode = ypi; *pcut = cpi;
    return 0;
}

static void to_bbclique (CCtsp_lpclique *q, BBtsp_lpclique *b)
{
    int s;
    b->segcount = q->segcount;
    b->nodes = (BBtsp_segment *) malloc ((q->segcount ? q->segcount : 1) * sizeof (BBtsp_segment));
    for (s = 0; s < q->segcount; s++) { b->nodes[s].lo = q->nodes[s].lo; b->nodes[s].hi = q->nodes[s].hi; }
}

/* -T: the cut's atom TSP (edge length = cliques crossed, as bbcheck builds it) as DIR/c<g>/c.tsp, rhs in c.rhs;
   -S: DIR/c<g>/c.body (mkproof -b of a Concorde -Y run on c.tsp) replaces the Held-Karp check by a stored proof */
static void cutproof_files (int g, BBtsp_lpcut_in *in, int ncount)
{
    char fn[1024];
    FILE *f;
    if (tdir) {
        BBdatagroup vd;
        int i, j, t;
        if (in->sense != 'G') return;
        BButil_init_datagroup (&vd);
        if (BBcuts_verify (in, ncount, 0, &t, &vd)) { fprintf (stderr, "cut %d: no cut TSP\n", g); return; }
        sprintf (fn, "%s/c%d", tdir, g); mkdir (fn, 0755);
        sprintf (fn, "%s/c%d/c.tsp", tdir, g);
        if (!(f = fopen (fn, "w"))) { perror (fn); return; }
        fprintf (f, "NAME: c%d\nTYPE: TSP\nCOMMENT: atom TSP of cut %d (rhs %d)\nDIMENSION: %d\n", g, g, in->rhs,
                 in->skel.atomcount);
        fprintf (f, "EDGE_WEIGHT_TYPE: EXPLICIT\nEDGE_WEIGHT_FORMAT: LOWER_DIAG_ROW\nEDGE_WEIGHT_SECTION\n");
        for (i = 0; i < in->skel.atomcount; i++) {
            for (j = 0; j <= i; j++) fprintf (f, "%d ", vd.adj[i][j]);
            fprintf (f, "\n");
        }
        fprintf (f, "EOF\n"); fclose (f);
        sprintf (fn, "%s/c%d/c.rhs", tdir, g);
        if ((f = fopen (fn, "w"))) { fprintf (f, "%d\n", in->rhs); fclose (f); }
        BButil_freedatagroup (&vd);
    }
    if (sdir) {
        sprintf (fn, "%s/c%d/c.body", sdir, g);
        if (!access (fn, R_OK)) { G[g].proof = strdup (fn); G[g].hk = 0; nsub++; }
    }
}

static void classify (int ncount)
{
    int g, j, type, rval, mask = BB_TYPE_SUBTOUR | BB_TYPE_COMB | BB_TYPE_STAR | BB_TYPE_BIPARTITION;
    int cnt[5] = {0, 0, 0, 0, 0};
    for (g = 0; g < gcount; g++) {
        CCtsp_lpcut *c = &G[g].src->cuts[G[g].i];
        BBtsp_lpcut_in in;
        BButil_init_lpcut_in (&in);
        in.cliquecount = c->cliquecount; in.dominocount = 0; in.rhs = c->rhs; in.sense = c->sense;
        in.cliques = (BBtsp_lpclique *) malloc (c->cliquecount * sizeof (BBtsp_lpclique));
        for (j = 0; j < c->cliquecount; j++) to_bbclique (&G[g].src->cliques[c->cliques[j]], &in.cliques[j]);
        in.skel.atomcount = c->skel.atomcount; in.skel.atoms = c->skel.atoms;
        rval = BBcuts_verify (&in, ncount, mask, &type, (BBdatagroup *) NULL);
        if (!silent && c->sense != 'G')
        {
            CCtsp_lpclique *q = &G[g].src->cliques[c->cliques[0]];
            printf ("cut %d: sense %c rhs %d, %d cliques, %d atoms, %d mods, class %s; clique 0:", g, c->sense, c->rhs,
                    c->cliquecount, c->skel.atomcount, c->modcount, (!rval && (type & mask)) ? "yes" : "none");
            for (j = 0; j < q->segcount; j++) printf (" %d-%d", q->nodes[j].lo, q->nodes[j].hi);
            for (j = 0; j < c->modcount; j++) printf (" mod %d:%d", c->mods[j].node, c->mods[j].mult - 128);
            printf ("\n");
        }
        if (!rval && (type & mask)) G[g].cls = type;
        else { G[g].cls = BB_NOCLASS; G[g].hk = 1; }
        if (verbose && G[g].hk) {
            printf ("hk cut %d: %c %d, %d cliques, %d skeleton atoms\n", g, c->sense, c->rhs, c->cliquecount,
                    c->skel.atomcount);
            if (verbose > 1) for (j = 0; j < c->cliquecount; j++) {
                CCtsp_lpclique *q = &G[g].src->cliques[c->cliques[j]];
                int t;
                printf ("  clique %d:", j);
                for (t = 0; t < q->segcount; t++) printf (" %d-%d", q->nodes[t].lo, q->nodes[t].hi);
                printf ("\n");
            }
        }
        if (G[g].hk && (tdir || sdir)) cutproof_files (g, &in, ncount);
        switch (G[g].cls) {
            case BB_TYPE_SUBTOUR: cnt[0]++; break;  case BB_TYPE_COMB: cnt[1]++; break;
            case BB_TYPE_STAR: cnt[2]++; break;     case BB_TYPE_BIPARTITION: cnt[3]++; break;
            default: cnt[4]++;
        }
        in.skel.atoms = NULL; in.skel.atomcount = 0;
        for (j = 0; j < c->cliquecount; j++) free (in.cliques[j].nodes);
        free (in.cliques);
    }
    printf ("cuts: %d subtour, %d comb, %d star, %d bipartition, %d need Held-Karp", cnt[0], cnt[1], cnt[2], cnt[3],
            cnt[4]);
    if (sdir) printf (" (%d of them by stored sub-proofs)", nsub);
    printf ("\n");
}

#define W(x) do { if (x) { fprintf (stderr, "write failed: %s\n", #x); return 1; } } while (0)

static int write_clique (CC_SFILE *f, CCtsp_lpclique *q, int nbits)
{
    int s;
    W (CCutil_swrite_bits (f, q->segcount, nbits));
    for (s = 0; s < q->segcount; s++) {
        W (CCutil_swrite_bits (f, q->nodes[s].lo, nbits));
        W (CCutil_swrite_bits (f, q->nodes[s].hi, nbits));
    }
    return 0;
}

static int write_proof (char *out, char *name, int ncount, int *perm, CCbigguy lpbound, CCdatagroup *dat)
{
    CC_SFILE *f = CCutil_sopen (out, "w");
    int i, j, k, nbits = CCutil_sbits (ncount), ncliq = 0, cbits;
    char pname[BBtsp_PROB_FILE_NAME_LEN];
    if (!f) { fprintf (stderr, "cannot open %s\n", out); return 1; }
    memset (pname, 0, sizeof (pname)); strncpy (pname, name, sizeof (pname) - 1);
    for (i = 0; i < BBtsp_PROB_FILE_NAME_LEN; i++) W (CCutil_swrite_char (f, pname[i]));
    W (CCutil_swrite_int (f, ncount));
    /* cuts, version 3: every cut lists its own cliques (no clique sharing) */
    W (CCutil_swrite_char (f, 3));
    W (CCutil_swrite_int (f, ncount));
    for (i = 0; i < gcount; i++) ncliq += G[i].src->cuts[G[i].i].cliquecount;
    W (CCutil_swrite_int (f, ncliq));
    for (i = 0; i < gcount; i++) {
        CCtsp_lpcut *c = &G[i].src->cuts[G[i].i];
        for (j = 0; j < c->cliquecount; j++) if (write_clique (f, &G[i].src->cliques[c->cliques[j]], nbits)) return 1;
    }
    W (CCutil_swrite_int (f, 0));                          /* dominos */
    cbits = CCutil_sbits (ncliq);
    W (CCutil_swrite_int (f, gcount));
    for (i = 0, k = 0; i < gcount; i++) {
        CCtsp_lpcut *c = &G[i].src->cuts[G[i].i];
        W (CCutil_swrite_int (f, c->cliquecount));
        W (CCutil_swrite_int (f, 0));
        W (CCutil_swrite_int (f, 0));
        W (CCutil_swrite_int (f, 0));
        W (CCutil_swrite_int (f, 0));
        W (CCutil_swrite_int (f, c->rhs));
        W (CCutil_swrite_char (f, c->sense));
        for (j = 0; j < c->cliquecount; j++) W (CCutil_swrite_bits (f, k++, cbits));
        W (CCtsp_write_skeleton (f, &c->skel, ncount));
    }
    for (i = 0; i < ncount; i++) W (CCutil_swrite_int (f, perm[i]));
    W (CCbigguy_swrite (f, lpbound));
    if (rootonly) T[0].child[0] = T[0].child[1] = -1, T[0].br = NULL;
    W (CCutil_swrite_int (f, rootonly ? 1 : tcount));
    for (i = 0; i < (rootonly ? 1 : tcount); i++) {
        node *n = &T[i];
        W (CCutil_swrite_int (f, i));
        W (CCutil_swrite_int (f, n->parent));
        W (CCutil_swrite_int (f, n->side));
        W (CCutil_swrite_int (f, n->child[0]));
        W (CCutil_swrite_int (f, n->child[1]));
        W (CCutil_swrite_int (f, n->br ? 1 : 0));
        if (n->br) {
            W (CCutil_swrite_int (f, n->br->ends[0]));
            W (CCutil_swrite_int (f, n->br->ends[1]));
            if (n->br->ends[0] == -1) {
                W (CCutil_swrite_int (f, n->br->clique->segcount));
                for (j = 0; j < n->br->clique->segcount; j++) {
                    W (CCutil_swrite_int (f, n->br->clique->nodes[j].lo));
                    W (CCutil_swrite_int (f, n->br->clique->nodes[j].hi));
                }
            } else W (CCutil_swrite_int (f, 0));
        }
        for (j = 0; j < nskip && skip[j] != i; j++);
        if (n->loaded && j == nskip) {
            CCbigguy *ypi, *cpi;
            if (build_dual (n, ncount, dat, &ypi, &cpi)) return 1;
            if (tamper && i == 1) {
                for (j = 0; j < gcount && CCbigguy_cmp (cpi[j], CCbigguy_ZERO); j++);
                if (j < gcount) { cpi[j] = ll2b (-1); printf ("tamper: row %d dual -2^-32\n", j); }
            }
            W (CCutil_swrite_int (f, gcount + n->depth));
            for (j = 0; j < ncount; j++) W (CCbigguy_swrite (f, ypi[j]));
            for (j = 0; j < gcount + n->depth; j++) W (CCbigguy_swrite (f, cpi[j]));
            free (ypi); free (cpi);
        } else W (CCutil_swrite_int (f, 0));
    }
    if (bodyonly) return CCutil_sclose (f);              /* a sub-proof: read_short_proof_work's part only */
    W (CCutil_swrite_int (f, gcount));                     /* cut list: class, isomorph, hk */
    for (i = 0; i < gcount; i++) {
        W (CCutil_swrite_int (f, G[i].cls));
        W (CCutil_swrite_int (f, -1));
        W (CCutil_swrite_int (f, G[i].hk));
    }
    W (CCutil_swrite_int (f, nsub));                       /* stored cut proofs: index + body bytes */
    for (i = 0; i < gcount; i++) {
        FILE *b;
        int ch;
        if (!G[i].proof) continue;
        W (CCutil_swrite_int (f, i));
        if (!(b = fopen (G[i].proof, "rb"))) { perror (G[i].proof); return 1; }
        while ((ch = getc (b)) != EOF) W (CCutil_swrite_char (f, (char) ch));
        fclose (b);
    }
    return CCutil_sclose (f);
}

int main (int ac, char **av)
{
    char *out = NULL, buf[1024], label[256];
    int i, k, ncount, *perm = NULL, rncount, leaves = 0, rbb, nopen = 0;
    double rub, rzeit;
    CCdatagroup dat;
    CCbigguy lpbound;
    FILE *f;

    for (i = 1; i < ac; i++) {
        if (!strcmp (av[i], "-o") && i + 1 < ac) out = av[++i];
        else if (!strcmp (av[i], "-q")) silent = 1;
        else if (!strcmp (av[i], "-v")) verbose++;
        else if (!strcmp (av[i], "-r")) rootonly = 1;
        else if (!strcmp (av[i], "-b")) bodyonly = 1;
        else if (!strcmp (av[i], "-K")) keepall = 1;
        else if (!strcmp (av[i], "-T") && i + 1 < ac) tdir = av[++i];
        else if (!strcmp (av[i], "-S") && i + 1 < ac) sdir = av[++i];
        else if (!strcmp (av[i], "-O") && i + 1 < ac) { skip = realloc (skip, ++nskip * sizeof (int)); skip[nskip - 1] = atoi (av[++i]); }
        else if (!strcmp (av[i], "-x")) tamper = 1;
        else name = av[i];
    }
    if (!name) { fprintf (stderr, "usage: mkproof [-o out.allproof] [-q] NAME\n"); return 1; }
    if (!out) { sprintf (buf, "%s.allproof", name); out = strdup (buf); }

    CCutil_init_datagroup (&dat);
    sprintf (buf, "%s.mas", name);
    if (CCutil_getmaster (buf, &ncount, &dat, &perm)) { fprintf (stderr, "cannot read %s\n", buf); return 1; }

    sprintf (buf, "%s.res", name);
    NC = ncount;
    if (!(f = fopen (buf, "r"))) {          /* a run that pruned at the root: NAME.opt and the leaf NAME.000 */
        sprintf (buf, "%s.opt", name);
        if (access (buf, R_OK) || !has_dual (name, 0)) { fprintf (stderr, "no %s.res, no finished root\n", name); return 1; }
        T = (node *) calloc (1, sizeof (node)); tcount = 1; rub = 0;
        T[0].status = BB_DONE_STATUS; T[0].parent = -1; T[0].child[0] = T[0].child[1] = -1; T[0].side = -1;
        T[0].pref = name;
    } else {
        if (fscanf (f, "%255s%d%lf%d%lf", label, &rncount, &rub, &rbb, &rzeit) != 5 || rncount != ncount) {
            fprintf (stderr, "bad restart header\n"); return 1;
        }
        if (parse_tree (f, -1, 0, name) != 0) return 1;
        fclose (f);
    }
    printf ("%s: %d nodes, restart upper bound %.0f, %d tree nodes, %d unit runs grafted\n", name, ncount, rub,
            tcount, nunits);

    for (k = 0; k < tcount; k++) {
        node *n = &T[k];
        int isleaf = (n->child[0] == -1 && n->child[1] == -1);
        if ((n->child[0] == -1) != (n->child[1] == -1)) { fprintf (stderr, "node %d has one child\n", k); return 1; }
        n->open = (isleaf && n->status != BB_DONE_STATUS);
        if (k == 0 || isleaf) {
            if (load_node (n, ncount)) return 1;
            leaves += isleaf; nopen += n->open;
        }
    }
    if (nopen) printf ("PARTIAL: %d open leaves (no unit run yet): check with bbcheck -p\n", nopen);
    for (k = 0; k < tcount; k++) {
        node *n = &T[k];
        if (!n->loaded) continue;
        n->gmap = (int *) malloc ((n->cuts.cutcount ? n->cuts.cutcount : 1) * sizeof (int));
        for (i = 0; i < n->cuts.cutcount; i++) {
            int br = n->cuts.cuts[i].branch, h = hist_branch (n, i);
            if (br && h < 0) { fprintf (stderr, "file %d: branch row %d not in history\n", n->id, i); return 1; }
            if (!br && h >= 0) nunflag++;
            n->gmap[i] = (br || h >= 0) ? -1 : add_cut (&n->cuts, i);
        }
    }
    /* branch of each inner node and the side of each child, from a leaf's history */
    for (k = 0; k < tcount; k++) {
        node *n = &T[k];
        int s[2], c;
        if (n->child[0] == -1) continue;
        for (i = 0; i < 2; i++) {
            node *l = &T[first_leaf (n->child[i])];
            CCtsp_branchobj *b = &l->hist[n->depth];
            s[i] = branch_side (b);
            if (!n->br) n->br = b;
            else if (!same_branch (n->br, b)) { fprintf (stderr, "node %d: children disagree on the branch\n", k); return 1; }
        }
        if (s[0] == s[1]) { fprintf (stderr, "node %d: both children on side %d\n", k, s[0]); return 1; }
        if (s[0] == 1) { c = n->child[0]; n->child[0] = n->child[1]; n->child[1] = c; }
        T[n->child[0]].side = 0; T[n->child[1]].side = 1;
    }
    {
        CCtsp_PROB_FILE *p = CCtsp_prob_read (T[0].pref, T[0].id);
        if (!p || CCtsp_prob_getexactlb (p, &lpbound)) { fprintf (stderr, "no exact lower bound in root file\n"); return 1; }
        CCtsp_prob_rclose (p);
    }
    printf ("root exact bound %.6f, %d leaves, %d distinct cuts\n", CCbigguy_bigguytod (lpbound), leaves, gcount);
    if (!keepall) drop_unused ();
    classify (ncount);
    if (bodyonly) {
        for (i = 0; i < gcount && G[i].cls != BB_NOCLASS; i++);
        if (i < gcount) { fprintf (stderr, "-b: cut %d has no template class (a sub-proof may not nest)\n", i); return 1; }
    }
    if (write_proof (out, name, ncount, perm, lpbound, &dat)) return 1;
    if (nunflag) printf ("%d unflagged rows matched a clique branch of their node's history\n", nunflag);
    if (nclamp) printf ("%d wrong-sign cut duals (LP noise) set to 0\n", nclamp);
    printf ("wrote %s\n", out);
    return 0;
}
