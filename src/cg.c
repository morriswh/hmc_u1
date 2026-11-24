#include "cg.h"

#include <stdlib.h>
#include <stdio.h>
#include <stdbool.h>
#include <omp.h>

// // this could be deleted
// static inline void matvec(double *restrict u, const double *restrict m, const double *restrict v, const int32_t size) {
// // #pragma omp parallel for
//     for (int32_t i = 0; i < size; i++) {
//         double re = 0; double im = 0;
//         const double *row = &m[2*(size_t)size*i];
//         for (int32_t j = 0; j < size; j++) {
//             double rem = row[2*j], imm = row[2*j+1];
//             double rev = v[2*j], imv = v[2*j+1];
//             u[2*i]   += rem*rev - imm*imv;
//             u[2*i+1] += rem*imv + imm*rev;
//         }
//         u[2*i] = re; u[2*i+1] = im;
//     }
// }
//
// static inline void diagvec(double *u, const double *restrict m, const double *restrict v, const int32_t size) {
//     // if m is a diagonal matrix, with real entries
//     for (int32_t i = 0; i < size; i++) {
//         double rem = m[2*i]; // imaginary part of m is always zero
//         double rev = v[2*i], imv = v[2*i+1];
//         u[2*i]   = rem*rev;
//         u[2*i+1] = rem*imv;
//     }
// }
//
// static inline double revecvec(const double *restrict u, const double *restrict v, const int32_t size) {
//     // returns real part of inner product, this is correct behavior for conjugate gradient
//     double sum = 0;
//     // u is conjugate transpose
// #pragma omp parallel for reduction(+:sum)
//     for (int32_t i = 0; i < size; i++) {
//         double reu = u[2*i], imu = u[2*i+1];
//         double rev = v[2*i], imv = v[2*i+1];
//         sum += reu*rev + imu*imv;
//     }
//     return sum;
// }
//
// static inline void vecadd(double *u, const double *v, const double c, const double *w, const int32_t size) {
//     // adds two complex vectors, second vector multiplied by real scalar
// #pragma omp parallel for
//     for (int32_t i = 0; i < size; i++) {
//         double rev = v[2*i], imv = v[2*i+1];
//         double rew = w[2*i], imw = w[2*i+1];
//         u[2*i]   = rev + c*rew;
//         u[2*i+1] = imv + c*imw;
//     }
// }

cg_t *cg_init(double *x, cg_op_t op, void *ctx, const double *b, int32_t size) {
    cg_t *cg = calloc(1,sizeof(cg_t));
    if (cg == NULL) goto bad_malloc;
    cg->b = b; cg->x = x; cg->size = size; cg->op = op, cg->ctx = ctx;

    // 2*size to handle complex values
    cg->r = malloc(2*cg->size * sizeof(double));
    if (cg->r == NULL) goto bad_malloc;
    cg->d = malloc(2*cg->size * sizeof(double));
    if (cg->d == NULL) goto bad_malloc;
    cg->Ad = malloc(2*cg->size * sizeof(double));
    if (cg->Ad == NULL) goto bad_malloc;

    return cg;

bad_malloc:
    cg_destroy(cg);
    fprintf(stderr, "NULL pointer in cg_init()!\n");
    return NULL;
}

void cg_destroy(cg_t *cg) {
    if (cg == NULL) return;
    free(cg->r); free(cg->d); free(cg->Ad);
    free(cg);
}

// static inline void cg_step(cg_t *cg) {
//     // iteration
//     // matvec(cg->Ad, cg->A, cg->d, cg->size); // FIX: A -> op
//     cg->op(cg->Ad, cg->d, cg->ctx);
//
//     double dAd = revecvec(cg->d, cg->Ad, cg->size);
//     double alpha = cg->r2/dAd;
//     vecadd(cg->x, cg->x,  alpha, cg->d,  cg->size); // xn = x + alpha d
//     vecadd(cg->r, cg->r, -alpha, cg->Ad, cg->size); // rn = r - alpha Ad
//     double rn2 = revecvec(cg->r, cg->r, cg->size);
//     double beta = rn2/cg->r2;
//     vecadd(cg->d, cg->r, beta, cg->d, cg->size);
//     cg->r2 = rn2;
// }

// int cg_solve(cg_t *cg, double tol, size_t max_iter) {
//     // compute r2 and b2 initially
//     // used for checking convergence
//     // if we b is a zero vector, the problem is trivial
//     // so we can just return x = 0
//     cg->b2 = revecvec(cg->b,cg->b,cg->size);
//     if (cg->b2 == 0) {
//         for (int32_t i = 0; i < 2*cg->size; i++) cg->x[i] = 0;
//         return 0;
//     }
//
//     // initial step
//     // get initial values of d, r, and r2
//     // using d first as temp, then overwriting it with r
//     // matvec(cg->d,cg->A,cg->x,cg->size); 
//     cg->op(cg->d, cg->x, cg->ctx);
//     vecadd(cg->r,cg->b,-1.0,cg->d,cg->size);
//     for (int32_t i = 0; i < 2*cg->size; i++) cg->d[i] = cg->r[i];
//     cg->r2 = revecvec(cg->r,cg->r,cg->size);
//
//     // run CG until convergence or max_iter
//     size_t count = 0; double tol2 = tol*tol;
//     bool converged = cg->r2 <= tol2*cg->b2;
//     while (count < max_iter && !converged) {
//         cg_step(cg); count++;
//         converged = cg->r2 <= tol2*cg->b2;
//     }
//     if (!converged) {
//         fprintf(stderr, "CG failed to converge in %zu iterations\n", count);
//         return -1;
//     }
//     return 0;
// }

int cg_solve(cg_t *cg, double tol, size_t max_iter) {
    size_t count = 0;
    double b2 = 0, rn2 = 0, dAd = 0;
    bool converged = false;

#pragma omp parallel
    {

#pragma omp for reduction(+:b2)
        for (int32_t i = 0; i < 2*cg->size; i++) b2 += cg->b[i]*cg->b[i];
        
        cg->op(cg->d, cg->x, cg->ctx);

#pragma omp for reduction(+:rn2)
        for (int32_t i = 0; i < 2*cg->size; i++) {
            cg->r[i] = cg->b[i] - cg->d[i];
            cg->d[i] = cg->r[i];
            rn2 += cg->r[i]*cg->r[i];
        }

        double r2 = rn2;
        const double tol2 = tol*tol;
        size_t cnt = 0; 
        bool conv = r2 <= tol2*b2;

        while (cnt < max_iter && !conv) {
            cg->op(cg->Ad, cg->d, cg->ctx);

#pragma omp single
            { dAd = 0; rn2 = 0;}

#pragma omp for reduction(+:dAd)
            for (int32_t i = 0; i < 2*cg->size; i++) dAd += cg->d[i]*cg->Ad[i];
            const double alpha = r2/dAd;

#pragma omp for reduction(+:rn2)
            for (int32_t i = 0; i < 2*cg->size; i++) {
                cg->x[i] += alpha * cg->d[i];
                cg->r[i] -= alpha * cg->Ad[i];
                rn2 += cg->r[i]*cg->r[i];
            }
            const double beta = rn2/r2;

#pragma omp for
            for (int32_t i = 0; i < 2*cg->size; i++) cg->d[i] = cg->r[i] + beta * cg->d[i];

            r2 = rn2;
            conv = r2 <= tol2*b2;
            cnt++;
        }

#pragma omp single
        { converged = conv; count = cnt; cg->r2 = r2; cg->b2 = b2; }

    }

    if (!converged) {
        fprintf(stderr, "CG failed to converge in %zu iterations\n", count);
        return -1;
    }

    return 0;
}
