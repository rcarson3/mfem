// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#include "../kernels.hpp"
#include "native.hpp"
#include "../dtensor.hpp"
#include "../../general/forall.hpp"
#include "native_gemv.hpp"

namespace mfem
{

void NativeBatchedLinAlg::AddMult(const DenseTensor &A, const Vector &x,
                                  Vector &y, real_t alpha, real_t beta,
                                  Op op) const
{
   const bool tr = (op == Op::T);

   const int m = A.SizeI();
   const int n = A.SizeJ();
   const int n_mat = A.SizeK();
   if (n_mat == 0) { return; }
   const int k = x.Size() / (tr ? m : n) / n_mat;

   const real_t *p_A = A.Read();
   const real_t *p_x = x.Read();
   real_t *p_y = beta == 0.0 ? y.Write() : y.ReadWrite();
   auto d_A = Reshape(p_A, m, n, n_mat);
   auto d_x = Reshape(p_x, (tr ? m : n), k, n_mat);
   auto d_y = Reshape(p_y, (tr ? n : m), k, n_mat);

   // A single right-hand side is a batched matrix-vector product.
   if (k == 1)
   {
      const int n_out = tr ? n : m;
      const int n_in = tr ? m : n;
      if (alpha == 0.0)
      {
         // Do not touch A or x, so that NaN or Inf there do not propagate.
         if (beta == 1.0) { return; }
         mfem::forall(n_mat * n_out, [=] MFEM_HOST_DEVICE (int idx)
         {
            const int i = idx % n_out, e = idx / n_out;
            d_y(i, 0, e) = (beta == 0.0) ? 0.0 : beta * d_y(i, 0, e);
         });
         return;
      }
      // Tuned kernels for small and medium matrices on a GPU.
      if (Device::Allows(Backend::CUDA | Backend::HIP | Backend::RAJA_CUDA |
                         Backend::RAJA_HIP) &&
          internal::batched_gemv::DeviceGemv(tr, m, n, n_mat, p_A, p_x, p_y,
                                             alpha, beta))
      {
         return;
      }
      // On the host, each iteration handles a whole matrix, reading A in
      // memory order so that the inner loops vectorize. For y = A x with
      // fewer than 4 rows the loop below over output entries is faster.
      if (!Device::Allows(Backend::DEVICE_MASK) && (tr || m >= 4))
      {
         mfem::forall(n_mat, [=] MFEM_HOST_DEVICE (int e)
         {
            if (!tr)
            {
               // y = A x as a sum of columns, ROWS rows at a time. Each
               // entry adds the terms in the same order as a dot product.
               constexpr int ROWS = 64;
               for (int i0 = 0; i0 < m; i0 += ROWS)
               {
                  const int nr = (m - i0 < ROWS) ? m - i0 : ROWS;
                  real_t dot[ROWS];
                  for (int i = 0; i < nr; i++) { dot[i] = 0.0; }
                  for (int j = 0; j < n; j++)
                  {
                     const real_t x_j = d_x(j, 0, e);
                     const real_t *A_j = &d_A(i0, j, e);
                     for (int i = 0; i < nr; i++) { dot[i] += A_j[i] * x_j; }
                  }
                  for (int i = 0; i < nr; i++)
                  {
                     real_t &y_i = d_y(i0 + i, 0, e);
                     y_i = (beta == 0.0) ? alpha * dot[i]
                                         : alpha * dot[i] + beta * y_i;
                  }
               }
            }
            else
            {
               // y = A^T x as one dot product per column of A, with SUMS
               // partial sums so that the products need not be added one
               // after another.
               constexpr int SUMS = 4;
               for (int i = 0; i < n; i++)
               {
                  const real_t *A_i = &d_A(0, i, e);
                  const real_t *x_e = &d_x(0, 0, e);
                  real_t sum[SUMS] = {};
                  int j = 0;
                  for (; j + SUMS <= m; j += SUMS)
                  {
                     for (int s = 0; s < SUMS; s++)
                     {
                        sum[s] += A_i[j + s] * x_e[j + s];
                     }
                  }
                  real_t dot = (sum[0] + sum[1]) + (sum[2] + sum[3]);
                  for (; j < m; j++) { dot += A_i[j] * x_e[j]; }
                  real_t &y_i = d_y(i, 0, e);
                  y_i = (beta == 0.0) ? alpha * dot : alpha * dot + beta * y_i;
               }
            }
         });
         return;
      }
      // Otherwise thread over every output entry rather than only over the
      // matrices, so that a GPU has enough parallelism.
      mfem::forall(n_mat * n_out, [=] MFEM_HOST_DEVICE (int idx)
      {
         const int i = idx % n_out;
         const int e = idx / n_out;
         real_t dot = 0.0;
         for (int j = 0; j < n_in; j++)
         {
            dot += (tr ? d_A(j, i, e) : d_A(i, j, e)) * d_x(j, 0, e);
         }
         d_y(i, 0, e) = (beta == 0.0) ? alpha * dot
                                      : alpha * dot + beta * d_y(i, 0, e);
      });
      return;
   }

   if (tr)
   {
      mfem::forall(n_mat, [=] MFEM_HOST_DEVICE (int i)
      {
         kernels::AddMultAtB(m, n, k, &d_A(0,0,i), &d_x(0,0,i), &d_y(0,0,i),
                             alpha, beta);
      });
   }
   else
   {
      mfem::forall(n_mat, [=] MFEM_HOST_DEVICE (int i)
      {
         kernels::AddMult(m, k, n, &d_A(0,0,i), &d_x(0,0,i), &d_y(0,0,i),
                          alpha, beta);
      });
   }

   // Alternative approach, threading also over the second index. Which one is
   // better?

   // mfem::forall(n_mat * k, [=] MFEM_HOST_DEVICE (int idx)
   // {
   //    const int i = idx % k;
   //    const int j = idx / k;
   //    kernels::Mult(m, n, &d_A(0,0,j), &d_x(0,i,j), &d_y(0,i,j));
   // });
}

void NativeBatchedLinAlg::Invert(DenseTensor &A) const
{
   const int m = A.SizeI();
   const int NE = A.SizeK();
   DenseTensor LU = A;
   Array<int> P(m*NE);

   LUFactor(LU, P);

   auto data_all = Reshape(LU.Read(), m, m, NE);
   auto piv_all  = Reshape(P.Read(), m, NE);
   auto inv_all  = Reshape(A.Write(), m, m, NE);

   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      // A^{-1} = U^{-1} L^{-1} P
      // X <- U^{-1} (set only the upper triangular part of X)
      real_t *X          = &inv_all(0, 0, e);
      real_t *x          = X;
      const real_t *data = &data_all(0, 0, e);
      const int *ipiv    = &piv_all(0, e);

      for (int k = 0; k < m; k++)
      {
         const real_t minus_x_k = -(x[k] = 1.0 / data[k + k * m]);
         for (int i = 0; i < k; i++)
         {
            x[i] = data[i + k * m] * minus_x_k;
         }
         for (int j = k - 1; j >= 0; j--)
         {
            const real_t x_j = (x[j] /= data[j + j * m]);
            for (int i = 0; i < j; i++)
            {
               x[i] -= data[i + j * m] * x_j;
            }
         }
         x += m;
      }

      // X <- X L^{-1} (use input only from the upper triangular part of X)
      {
         int k = m - 1;
         for (int j = 0; j < k; j++)
         {
            const real_t minus_L_kj = -data[k + j * m];
            for (int i = 0; i <= j; i++)
            {
               X[i + j * m] += X[i + k * m] * minus_L_kj;
            }
            for (int i = j + 1; i < m; i++)
            {
               X[i + j * m] = X[i + k * m] * minus_L_kj;
            }
         }
      }
      for (int k = m - 2; k >= 0; k--)
      {
         for (int j = 0; j < k; j++)
         {
            const real_t L_kj = data[k + j * m];
            for (int i = 0; i < m; i++)
            {
               X[i + j * m] -= X[i + k * m] * L_kj;
            }
         }
      }

      // X <- X P
      for (int k = m - 1; k >= 0; k--)
      {
         const int piv_k = ipiv[k] - 1;
         if (k != piv_k)
         {
            for (int i = 0; i < m; i++)
            {
               kernels::internal::Swap(X[i + k * m], X[i + piv_k * m]);
            }
         }
      }
   });
}

void NativeBatchedLinAlg::LUFactor(DenseTensor &A, Array<int> &P) const
{
   const int m = A.SizeI();
   const int NE = A.SizeK();
   P.SetSize(m*NE);

   auto data_all = Reshape(A.ReadWrite(), m, m, NE);
   auto ipiv_all = Reshape(P.Write(), m, NE);
   Array<bool> pivot_flag(1);
   pivot_flag[0] = true;
   bool *d_pivot_flag = pivot_flag.ReadWrite();

   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      const bool flag = kernels::LUFactor(&data_all(0,0,e), m, &ipiv_all(0,e));
      if (!flag) { d_pivot_flag[0] = false; }
   });

   MFEM_VERIFY(pivot_flag.HostRead()[0], "Batch LU factorization failed");
}

void NativeBatchedLinAlg::LUSolve(const DenseTensor &LU, const Array<int> &P,
                                  Vector &x) const
{
   const int m = LU.SizeI();
   const int n_mat = LU.SizeK();
   const int n_rhs = x.Size() / m / n_mat;

   auto d_LU = Reshape(LU.Read(), m, m, n_mat);
   auto d_P = Reshape(P.Read(), m, n_mat);
   auto d_x = Reshape(x.ReadWrite(), m, n_rhs, n_mat);

   mfem::forall(n_mat * n_rhs, [=] MFEM_HOST_DEVICE (int idx)
   {
      const int i_rhs = idx % n_rhs;
      const int i_mat = idx / n_rhs;

      kernels::LUSolve(&d_LU(0,0,i_mat), m, &d_P(0,i_mat), &d_x(0,i_rhs,i_mat));
   });
}

}
