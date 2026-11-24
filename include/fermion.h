#ifndef FERMION_H
#define FERMION_H

#include <stdint.h>
#include "u1.h"

// compute site neighbors for use in dirac operator
// nbfs: n(eigh)b(or) f(ermion) s(ites)
// lat: the lattice
// n: lattice site index
void compute_neighbors(int32_t nbfs[8], const lattice_t *lat, const int32_t n);

// this is the Dirac operator at a site 'n'
// b: output array
// x: input array
// n:  lattice site index
// lat: the lattice
// nbfs: n(eigh)b(or) f(ermion) s(ites)
void dirac_op(double *b, const double *x, const int32_t n, const lattice_t *lat, const int32_t nbfs[8]);
// this is the Hermitian conjugate to dirac_op 
// the only diferenc is the signs on the gamma matrices
// due to gamma 5 Hermiticity
void dirac_dag_op(double *b, const double *x, const int32_t n, const lattice_t *lat, const int32_t nbfs[8]);

#endif // !FERMION_H
