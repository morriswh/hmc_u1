/* Conjugate gradient solver
 * Author: Wayne Henry Morris III
 * Contact: wmorris@mf.me
 * Description: A basic bi-conjugate gradient (stabalized) solver written in C. 
 * Allows one to initialize memory for handling internal operations and free 
 * that memory separately. This way, cg_solve can be called repeatedly without 
 * repeated allocations and frees.
 */

#ifndef BICGSTAB_H
#define BICGSTAB_H

#include <stdint.h>
#include <stddef.h>

// TODO: implement a preconditioner, LU, red-black
// TODO: fix the inner products to be proper complex valued inner products, you are just keepign the real part right now

typedef void (*bicgstab_op_t)(double *out, const double *in, void *ctx);

typedef struct {
    bicgstab_op_t op;
    void *ctx; // this will point to external function
    const double *b;
    double *x; // same goes for this one, this comes from outside
    // inner stuff
    double *r, *r0, *p, *v, *t; // these will be internally allocated and freed
                        // M is what the lit calls M^{-1}
    int32_t size;
} bicgstab_t;

bicgstab_t *bicgstab_init(double *x, bicgstab_op_t op, void *ctx, const double *b, int32_t size);
int bicgstab_solve(bicgstab_t *bicgstab, double tol, size_t max_iter);
void bicgstab_destroy(bicgstab_t *bicgstab);

#endif // !BICGSTAB_H
