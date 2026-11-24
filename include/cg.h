/* Conjugate gradient solver
 * Author: Wayne Henry Morris III
 * Contact: wmorris@mf.me
 * Description: A basic conjugate gradient solver written in C. Allows one to 
 * initialize memory for handling internal operations and free that memory 
 * separately. This way, cg_solve can be called repeatedly without repeated 
 * allocations and frees.
 */

#ifndef CG_H
#define CG_H

#include <stdint.h>
#include <stddef.h>

// TODO: implement a preconditioner, LU, red-black

typedef void (*cg_op_t)(double *out, const double *in, void *ctx);

typedef struct {
    cg_op_t op;
    void *ctx; // this will point to external function
    const double *b;
    double *x; // same goes for this one, this comes from outside
    // inner stuff
    double *r, *d, *Ad; // these will be internally allocated and freed
                        // M is what the lit calls M^{-1}
    double r2, b2;
    int32_t size;
} cg_t;

cg_t *cg_init(double *x, cg_op_t op, void *ctx, const double *b, int32_t size);
int cg_solve(cg_t *cg, double tol, size_t max_iter);
void cg_destroy(cg_t *cg);

#endif // !CG_H
