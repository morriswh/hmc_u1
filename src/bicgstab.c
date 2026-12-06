#include "bicgstab.h"

#include <stdlib.h>
#include <stdio.h>
#include <stdbool.h>
#include <omp.h>

bicgstab_t *bicgstab_init(double *x, bicgstab_op_t op, void *ctx, const double *b, int32_t size) {
    bicgstab_t *bcgs = calloc(1,sizeof(bicgstab_t));
    if (bcgs == NULL) goto bad_malloc;
    bcgs->b = b; bcgs->x = x; bcgs->size = size; bcgs->op = op, bcgs->ctx = ctx;

    // 2*size to handle complex values
    bcgs->r = malloc(2*bcgs->size * sizeof(double));
    if (bcgs->r == NULL) goto bad_malloc;
    bcgs->r0 = malloc(2*bcgs->size * sizeof(double));
    if (bcgs->r0 == NULL) goto bad_malloc;
    bcgs->p = malloc(2*bcgs->size * sizeof(double));
    if (bcgs->p == NULL) goto bad_malloc;
    bcgs->v = malloc(2*bcgs->size * sizeof(double));
    if (bcgs->v == NULL) goto bad_malloc;
    bcgs->t = malloc(2*bcgs->size * sizeof(double));
    if (bcgs->t == NULL) goto bad_malloc;

    return bcgs;

bad_malloc:
    bicgstab_destroy(bcgs);
    fprintf(stderr, "NULL pointer in bicgstab_init()!\n");
    return NULL;
}

void bicgstab_destroy(bicgstab_t *bicgstab) {
    if (bicgstab == NULL) return;
    free(bicgstab->r); free(bicgstab->r0); free(bicgstab->p);
    free(bicgstab->v); free(bicgstab->t);
    free(bicgstab);
}

int bicgstab_solve(bicgstab_t *bc, double tol, size_t max_iter) {
    size_t count = 0;
    // int32_t err = 0;
    double b2 = 0, r2 = 0, rho = 0, prho = 0, r0v = 0, ts = 0, tt = 0;
    bool converged = false;

#pragma omp parallel
    {
#pragma omp for reduction(+:b2)
        for (int32_t i = 0; i < 2*bc->size; i++) b2 += bc->b[i]*bc->b[i];
        
        bc->op(bc->v, bc->x, bc->ctx);

#pragma omp for reduction(+:rho,r2)
        for (int32_t i = 0; i < 2*bc->size; i++) {
            // r = b - A*x_0
            bc->r[i] = bc->b[i] - bc->v[i];
            bc->p[i] = bc->r[i];
            // bc->r0[i] = bc->r[i];
            bc->r0[i] = bc->r[i] + (double)rand()/RAND_MAX;
            // can replace this with (r̂_0, r_0) != 0
            // , random r̂ != r
            // this apparently improves stability
            rho += bc->r0[i]*bc->r[i];
            r2 += bc->r[i]*bc->r[i]; //compute residual
        }

        double tr2 = r2;
        const double tol2 = tol*tol;
        bool conv = tr2 <= tol2*b2;
        size_t cnt = 0; 

        while (cnt < max_iter && !conv) {
            bc->op(bc->v, bc->p, bc->ctx);

#pragma omp single
            {
                prho = rho; 
                r0v = 0; ts = 0; tt = 0, r2 = 0, rho = 0;
            }

#pragma omp for reduction(+:r0v)
            for (int32_t i = 0; i < 2*bc->size; i++) r0v += bc->r0[i]*bc->v[i];
            // if (r0v == 0) {
            //     fprintf(stderr, "r0v is zero.\n");
            //     err++;
            // }
            const double alpha = prho/r0v;

#pragma omp for
            for (int32_t i = 0; i < 2*bc->size; i++) {
                bc->x[i] += alpha * bc->p[i]; // h
                bc->r[i] -= alpha * bc->v[i]; // s
            }
            // check convergence here as well?
            // we could but we would then need to break up the 
            // parallel block into two

            bc->op(bc->t, bc->r, bc->ctx); // t = As

#pragma omp for reduction(+:ts,tt)
            for (int32_t i = 0; i < 2*bc->size; i++) {
                ts += bc->t[i]*bc->r[i];
                tt += bc->t[i]*bc->t[i];
            }
            // if (tt == 0) {
            //     fprintf(stderr, "tt is zero.\n");
            //     err++;
            // }
            const double omega = ts/tt;
            // if (omega == 0) {
            //     fprintf(stderr, "omega is zero.\n");
            //     err++;
            // }

#pragma omp for reduction(+:r2)
            for (int32_t i = 0; i < 2*bc->size; i++) {
                bc->x[i] += omega * bc->r[i]; // x
                bc->r[i] -= omega * bc->t[i]; // r
                r2 += bc->r[i]*bc->r[i]; //compute residual
            }
            // check convergence

#pragma omp for reduction(+:rho)
            for (int32_t i = 0; i < 2*bc->size; i++) {
                rho += bc->r0[i]*bc->r[i];
            }
            const double beta = (rho/prho)*(alpha/omega);

#pragma omp for
            for (int32_t i = 0; i < 2*bc->size; i++) {
                bc->p[i] = bc->r[i] + beta * ( bc->p[i] - omega * bc->v[i] );
            }

            tr2 = r2;
            conv = tr2 <= tol2*b2;
            cnt++;
        }

#pragma omp single
        { converged = conv; count = cnt; }
    }

    // if (err > 0) {
    //     fprintf(stderr, "Encountered %d zeros.\n", err);
    //     return -1;
    // }

    if (!converged) {
        fprintf(stderr, "BiCGStab failed to converge in %zu iterations (residual = %lf)\n", count, r2);
        return -1;
    }

    return 0;
}

// the algorithm:
//
// r_0 = b − Ax_0
// Choose an arbitrary vector r̂_0 such that (r̂_0, r_0) ≠ 0, e.g., r̂_0 = r_0
// ρ_0 = (r̂_0, r_0)
// p_0 = r_0
// For i = 1, 2, 3, …
//     v = A p_(i−1)
//     α = ρ_(i−1)/(r̂_0, v)
//     h = xi−1 + αpi−1
//     s = ri−1 − αv
//     If h is accurate enough, i.e., if s is small enough, then set xi = h and quit
//     t = As
//     ω = (t, s)/(t, t)
//     xi = h + ωs
//     ri = s − ωt
//     If xi is accurate enough, i.e., if ri is small enough, then quit
//     ρi = (r̂0, ri)
//     β = (ρi/ρi−1)(α/ω)
//     pi = ri + β(pi−1 − ωv)
