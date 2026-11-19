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

// Implementations of classes FABilinearFormExtension, EABilinearFormExtension,
// PABilinearFormExtension and MFBilinearFormExtension.

#include "nonlinearform.hpp"
#include "restriction.hpp"
#include "ceed/interface/util.hpp"
#include "../general/forall.hpp"
#include "../linalg/densemat.hpp"
#include "../linalg/batched/batched.hpp"
#include "../linalg/batched/native_gemv.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace mfem
{

NonlinearFormExtension::NonlinearFormExtension(const NonlinearForm *nlf)
   : Operator(nlf->FESpace()->GetVSize()), nlf(nlf) { }

PANonlinearFormExtension::PANonlinearFormExtension(const NonlinearForm *nlf,
                                                   const ElementDofOrdering edf_):
   NonlinearFormExtension(nlf),
   fes(*nlf->FESpace()),
   dnfi(*nlf->GetDNFI()),
   edf(edf_),
   elemR(fes.GetElementRestriction(edf)),
   paGrad(*this)
{
   if (!DeviceCanUseCeed())
   {
      //elemR = fes.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC);
      // TODO: optimize for the case when 'elemR' is identity
      xe.SetSize(elemR->Height(), Device::GetMemoryType());
      ye.SetSize(elemR->Height(), Device::GetMemoryType());
   }
   ye.UseDevice(true);
}

real_t PANonlinearFormExtension::GetGridFunctionEnergy(const Vector &x) const
{
   real_t energy = 0.0;

   elemR->Mult(x, xe);
   for (int i = 0; i < dnfi.Size(); i++)
   {
      energy += dnfi[i]->GetLocalStateEnergyPA(xe);
   }
   return energy;
}

void PANonlinearFormExtension::Assemble()
{
   MFEM_VERIFY(nlf->GetInteriorFaceIntegrators().Size() == 0 &&
               nlf->GetBdrFaceIntegrators().Size() == 0,
               "face integrators are not supported yet");

   for (int i = 0; i < dnfi.Size(); ++i) { dnfi[i]->AssemblePA(fes); }
}

void PANonlinearFormExtension::Mult(const Vector &x, Vector &y) const
{
   if (!DeviceCanUseCeed())
   {
      ye = 0.0;
      elemR->Mult(x, xe);
      for (int i = 0; i < dnfi.Size(); ++i) { dnfi[i]->AddMultPA(xe, ye); }
      elemR->MultTranspose(ye, y);
   }
   else
   {
      y.UseDevice(true); // typically this is a large vector, so store on device
      y = 0.0;
      for (int i = 0; i < dnfi.Size(); ++i)
      {
         dnfi[i]->AddMultPA(x, y);
      }
   }
}

Operator &PANonlinearFormExtension::GetGradient(const Vector &x) const
{
   paGrad.AssembleGrad(x);
   return paGrad;
}

void PANonlinearFormExtension::Update()
{
   height = width = fes.GetVSize();
   elemR = fes.GetElementRestriction(edf);
   xe.SetSize(elemR->Height());
   ye.SetSize(elemR->Height());
   paGrad.Update();
}

PANonlinearFormExtension::PAGradient::PAGradient(const PANonlinearFormExtension
                                                 &e):
   Operator(e.Height()), ext(e)
{ }

void PANonlinearFormExtension::PAGradient::AssembleGrad(const Vector &g)
{
   if (DeviceCanUseCeed())
   {
      for (int i = 0; i < ext.dnfi.Size(); ++i)
      {
         MFEM_VERIFY(dynamic_cast<VectorConvectionNLFIntegrator *>
                     (ext.dnfi[i]) == nullptr,
                     "VectorConvectionNLFIntegrator PA gradients are not supported "
                     "with the libCEED backend");
      }
   }

   ext.elemR->Mult(g, ext.xe);
   for (int i = 0; i < ext.dnfi.Size(); ++i)
   {
      ext.dnfi[i]->AssembleGradPA(ext.xe, ext.fes);
   }
}

// With a single domain integrator and an ElementRestriction, let the integrator
// apply the gradient through the restriction (NonlinearFormIntegrator::
// MultGradPARestricted) if it can; returns false otherwise.
bool PANonlinearFormExtension::PAGradient::RestrictedMult(const Vector &x,
                                                          Vector &y,
                                                          bool transpose) const
{
   if (ext.dnfi.Size() != 1) { return false; }
   const auto *er = dynamic_cast<const ElementRestriction*>(ext.elemR);
   if (er == nullptr) { return false; }
   return ext.dnfi[0]->MultGradPARestricted(*er, x, ext.ye, y, transpose);
}

void PANonlinearFormExtension::PAGradient::Mult(const Vector &x,
                                                Vector &y) const
{
   MFEM_PERF_SCOPE("PANonlinearFormExtension::PAGradient::Mult");
   if (RestrictedMult(x, y, false)) { return; }
   ext.ye = 0.0;
   ext.elemR->Mult(x, ext.xe);
   for (int i = 0; i < ext.dnfi.Size(); ++i)
   {
      ext.dnfi[i]->AddMultGradPA(ext.xe, ext.ye);
   }
   ext.elemR->MultTranspose(ext.ye, y);
}

// Apply the transpose of the partially-assembled gradient operator. The
// element-restriction structure is identical to the forward operation since
// the global gradient K = R^T K_e R has transpose K^T = R^T K_e^T R, leaving
// R and R^T in place. Only the per-integrator action differs, dispatching
// to AddMultTransposeGradPA on each domain integrator.
void PANonlinearFormExtension::PAGradient::MultTranspose(const Vector &x,
                                                         Vector &y) const
{
   MFEM_PERF_SCOPE("PANonlinearFormExtension::PAGradient::MultTranspose");
   if (RestrictedMult(x, y, true)) { return; }
   ext.ye = 0.0;
   ext.elemR->Mult(x, ext.xe);
   for (int i = 0; i < ext.dnfi.Size(); ++i)
   {
      ext.dnfi[i]->AddMultTransposeGradPA(ext.xe, ext.ye);
   }
   ext.elemR->MultTranspose(ext.ye, y);
}

void PANonlinearFormExtension::PAGradient::AssembleDiagonal(Vector &diag) const
{
   MFEM_ASSERT(diag.Size() == Height(),
               "Vector for holding diagonal has wrong size!");
   ext.ye = 0.0;
   for (int i = 0; i < ext.dnfi.Size(); ++i)
   {
      ext.dnfi[i]->AssembleGradDiagonalPA(ext.ye);
   }
   ext.elemR->MultTranspose(ext.ye, diag);
}

void PANonlinearFormExtension::PAGradient::Update()
{
   height = width = ext.Height();
}

bool EANodeBlockMatrix::Setup(const ElementRestriction &er, int ndof_elem,
                              int nelem, int nodes, bool by_vdim)
{
   nd = ndof_elem; ne = nelem; ndofs = nodes; byvdim = by_vdim; ready = false;
   const int *gm = er.GatherMap().HostRead();
   for (int i = 0; i < nd * ne; i++) { if (gm[i] < 0) { return false; } }

   // Block columns of each row: the nodes sharing an element with it
   std::vector<std::vector<int>> rows(ndofs);
   for (int e = 0; e < ne; e++)
   {
      for (int a = 0; a < nd; a++)
      {
         std::vector<int> &row = rows[gm[a + nd * e]];
         for (int b = 0; b < nd; b++) { row.push_back(gm[b + nd * e]); }
      }
   }
   row_ptr.SetSize(ndofs + 1);
   row_ptr.HostWrite();
   row_ptr[0] = 0;
   for (int i = 0; i < ndofs; i++)
   {
      std::vector<int> &row = rows[i];
      std::sort(row.begin(), row.end());
      row.erase(std::unique(row.begin(), row.end()), row.end());
      row_ptr[i + 1] = row_ptr[i] + static_cast<int>(row.size());
   }
   const int nblocks = row_ptr[ndofs];
   col.SetSize(nblocks);
   col.HostWrite();
   diag_slot.SetSize(ndofs);
   diag_slot.HostWrite();
   int *h_colw = col.HostWrite();
   for (int i = 0; i < ndofs; i++)
   {
      std::copy(rows[i].begin(), rows[i].end(), h_colw + row_ptr[i]);
   }
   const int *h_col = col.HostRead();
   auto slot = [&](int i, int j)
   {
      const int *begin = h_col + row_ptr[i], *end = h_col + row_ptr[i + 1];
      return static_cast<int>(std::lower_bound(begin, end, j) - h_col);
   };
   transposed.SetSize(nblocks);
   transposed.HostWrite();
   for (int i = 0; i < ndofs; i++)
   {
      // a node of no element has no blocks (and no diagonal block)
      diag_slot[i] = (row_ptr[i] < row_ptr[i + 1]) ? slot(i, i) : -1;
      for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++)
      {
         transposed[k] = slot(h_col[k], i);
      }
   }

   // Contributions of every block, in element order
   Array<int> count(nblocks);
   count = 0;
   for (int e = 0; e < ne; e++)
   {
      for (int a = 0; a < nd; a++)
      {
         for (int b = 0; b < nd; b++)
         {
            count[slot(gm[a + nd * e], gm[b + nd * e])]++;
         }
      }
   }
   contrib_ptr.SetSize(nblocks + 1);
   contrib_ptr.HostWrite();
   contrib_ptr[0] = 0;
   for (int k = 0; k < nblocks; k++)
   {
      contrib_ptr[k + 1] = contrib_ptr[k] + count[k];
   }
   contrib_elem.SetSize(contrib_ptr[nblocks]);
   contrib_elem.HostWrite();
   contrib_pair.SetSize(contrib_ptr[nblocks]);
   contrib_pair.HostWrite();
   count = 0;
   for (int e = 0; e < ne; e++)
   {
      for (int a = 0; a < nd; a++)
      {
         for (int b = 0; b < nd; b++)
         {
            const int k = slot(gm[a + nd * e], gm[b + nd * e]);
            const int p = contrib_ptr[k] + count[k]++;
            contrib_elem[p] = e;
            contrib_pair[p] = a + nd * b;
         }
      }
   }
   // Sliced ELL layout of the blocks
   C = Device::Allows(Backend::DEVICE_MASK) ? 32 : 1;
   const int nslices = (ndofs + C - 1) / C;
   slice_ptr.SetSize(nslices + 1);
   slice_ptr.HostWrite();
   slice_ptr[0] = 0;
   for (int sl = 0; sl < nslices; sl++)
   {
      int len = 0;
      for (int i = sl * C; i < std::min(ndofs, (sl + 1) * C); i++)
      {
         len = std::max(len, row_ptr[i + 1] - row_ptr[i]);
      }
      slice_ptr[sl + 1] = slice_ptr[sl] + len * C;
   }
   const int npos = slice_ptr[nslices];
   MFEM_VERIFY(npos <= std::numeric_limits<int>::max() / 9,
               "UseNodeBlockGradient: too many blocks for int indices");
   sell_col.SetSize(npos);
   sell_col.HostWrite();
   sell_col = -1;
   sell_tr.SetSize(npos);
   sell_tr.HostWrite();
   sell_tr = 0;
   vbase.SetSize(nblocks);
   vbase.HostWrite();
   diag_base.SetSize(ndofs);
   diag_base.HostWrite();
   auto pos_of = [&](int i, int kk)
   { return slice_ptr[i / C] + kk * C + i % C; };
   auto base_of = [&](int i, int kk)
   { return 9 * slice_ptr[i / C] + 9 * kk * C + i % C; };
   for (int i = 0; i < ndofs; i++)
   {
      for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++)
      {
         vbase[k] = base_of(i, k - row_ptr[i]);
      }
   }
   for (int i = 0; i < ndofs; i++)
   {
      for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++)
      {
         const int p = pos_of(i, k - row_ptr[i]);
         sell_col[p] = h_col[k];
         sell_tr[p] = vbase[transposed[k]];
      }
      diag_base[i] = (diag_slot[i] >= 0) ? vbase[diag_slot[i]] : -1;
   }
   vals.SetSize(9 * npos, Device::GetMemoryType());
   vals.UseDevice(true);
   vals = 0.0; // padding stays zero
   ready = true;
   return true;
}

void EANodeBlockMatrix::Assemble(const Vector &ea_data)
{
   const int n = 3 * nd, nd_ = nd;
   const auto d_ptr = contrib_ptr.Read();
   const auto d_elem = contrib_elem.Read();
   const auto d_pair = contrib_pair.Read();
   const real_t *d_ea = ea_data.Read();
   const auto d_vbase = vbase.Read();
   const int lanes = C;
   real_t *d_vals = vals.ReadWrite();
   // Entry (c, d) of the block of test node a and trial node b of element e is
   // ea_data(b + nd d, a + nd c, e)
   mfem::forall(9 * col.Size(), [=] MFEM_HOST_DEVICE (int idx)
   {
      const int k = idx / 9, r = idx % 9, c = r % 3, d = r / 3;
      real_t sum = 0.0;
      for (int p = d_ptr[k]; p < d_ptr[k + 1]; p++)
      {
         const int a = d_pair[p] % nd_, b = d_pair[p] / nd_;
         const size_t off = static_cast<size_t>(d_elem[p]) * n * n +
                            static_cast<size_t>(b + nd_ * d) +
                            static_cast<size_t>(n) * (a + nd_ * c);
         sum += d_ea[off];
      }
      d_vals[d_vbase[k] + (c + 3 * d) * lanes] = sum;
   });
}

void EANodeBlockMatrix::Mult(const Vector &x, Vector &y, bool transpose) const
{
   const int nodes = ndofs, lanes = C;
   const bool t = byvdim;
   const auto d_sptr = slice_ptr.Read();
   const auto d_col = sell_col.Read();
   const auto d_tr = sell_tr.Read();
   const real_t *d_vals = vals.Read();
   const auto X = Reshape(x.Read(), t ? 3 : nodes, t ? nodes : 3);
   auto Y = Reshape(y.Write(), t ? 3 : nodes, t ? nodes : 3);
   mfem::forall(nodes, [=] MFEM_HOST_DEVICE (int i)
   {
      const int sl = i / lanes, lane = i % lanes;
      const int len = (d_sptr[sl + 1] - d_sptr[sl]) / lanes;
      real_t sum[3] = {0.0, 0.0, 0.0};
      for (int kk = 0; kk < len; kk++)
      {
         const int p = d_sptr[sl] + kk * lanes + lane;
         const int j = d_col[p];
         if (j < 0) { continue; }
         const real_t xj[3] = {X(t ? 0 : j, t ? j : 0), X(t ? 1 : j, t ? j : 1),
                               X(t ? 2 : j, t ? j : 2)
                              };
         // A^T: block (i, j) of A^T is block (j, i) of A, transposed
         const int base = transpose ? d_tr[p] :
                          9 * d_sptr[sl] + 9 * kk * lanes + lane;
         for (int c = 0; c < 3; c++)
         {
            for (int d = 0; d < 3; d++)
            {
               const int m = transpose ? d + 3 * c : c + 3 * d;
               sum[c] += d_vals[base + m * lanes] * xj[d];
            }
         }
      }
      for (int c = 0; c < 3; c++) { Y(t ? c : i, t ? i : c) = sum[c]; }
   });
}

void EANodeBlockMatrix::GetDiagonal(Vector &diag) const
{
   const int nodes = ndofs, lanes = C;
   const bool t = byvdim;
   const auto d_diag = diag_base.Read();
   const real_t *d_vals = vals.Read();
   auto D = Reshape(diag.Write(), t ? 3 : nodes, t ? nodes : 3);
   mfem::forall(nodes, [=] MFEM_HOST_DEVICE (int i)
   {
      for (int c = 0; c < 3; c++)
      {
         D(t ? c : i, t ? i : c) = (d_diag[i] >= 0) ?
                                   d_vals[d_diag[i] + 4 * c * lanes] : 0.0;
      }
   });
}

bool EANonlinearFormExtension::UsesNodeBlocks() const
{
   if (!nlf->GetNodeBlockGradient()) { return false; }
   // FULL assembly builds its own matrix from the element matrices
   if (dynamic_cast<const FANonlinearFormExtension*>(this)) { return false; }
   if (!node_blocks_setup)
   {
      node_blocks_setup = true;
      const auto *er = dynamic_cast<const ElementRestriction*>(elemR);
      if (er && fes.GetVDim() == 3)
      {
         node_blocks.Setup(*er, fes.GetTypicalFE()->GetDof(), ne,
                           fes.GetNDofs(),
                           fes.GetOrdering() == Ordering::byVDIM);
      }
      MFEM_VERIFY(node_blocks.Ready(), "UseNodeBlockGradient: needs a vector "
                  "space of dimension 3 with an ElementRestriction");
   }
   return true;
}

EANonlinearFormExtension::EANonlinearFormExtension(const NonlinearForm *nlf,
                                                   const ElementDofOrdering edf_):
   PANonlinearFormExtension(nlf, edf_), eaGrad(*this)
{
   ne = fes.GetMesh()->GetNE();
   elemDofs = fes.GetTypicalFE()->GetDof() * fes.GetTypicalFE()->GetDim();
   ea_data.SetSize(ne * elemDofs * elemDofs, Device::GetMemoryType());
   ea_data.UseDevice(true);
}

EANonlinearFormExtension::EAGradient::EAGradient(const EANonlinearFormExtension
                                                 &e):
   Operator(e.Height()), ext(e)
{ }

void EANonlinearFormExtension::EAGradient::AssembleGrad(const Vector &g)
{
   ext.elemR->Mult(g, ext.xe);
   for (int i = 0; i < ext.dnfi.Size(); ++i)
   {
      ext.dnfi[i]->AssembleGradEA(ext.xe, ext.fes, ext.ea_data);
   }
   if (ext.UsesNodeBlocks()) { ext.node_blocks.Assemble(ext.ea_data); }
}

// Element matrices A(i, j, e) couple input (trial) dof i to output (test) dof
// j, with i the fastest index. As a column-major block of a DenseTensor, the
// element action y_e(j) = sum_i A(i, j, e) x_e(i) is therefore y_e = A_e^T x_e,
// and the transpose action is y_e = A_e x_e. The element-restriction scatter
// R^T is the same for both, since only the inner element block flips.
void EANonlinearFormExtension::EAGradient::ElementMult(BatchedLinAlg::Op op)
const
{
   // Alias ea_data every call rather than keeping a member DenseTensor: an
   // alias copies the validity flags of ea_data at the time it is made, so it
   // must be made after the element matrices are assembled.
   DenseTensor A;
   A.NewMemoryAndSize(ext.ea_data.GetMemory(), ext.elemDofs, ext.elemDofs,
                      ext.ne, false);
   BatchedLinAlg::AddMult(A, ext.xe, ext.ye, 1.0, 0.0, op);
}

// Apply the gradient element by element: gather the element's entries of x,
// multiply by op(A_e), and add the result into y.
//
// On a GPU this runs the native batched gemv kernels with an input that gathers
// x_e from x (unless MAGMA is the active batched backend). By default the
// products are stored in the E-vector ye and summed into y by
// ElementRestriction::MultTranspose, so the result is the same from run to run.
// With atomic == true the kernels add the products directly into y with atomic
// additions instead: this skips the E-vector, but the order of the additions,
// and so the rounding of y, can change from run to run.
//
// On the host neither E-vector is used. Elements are visited in order, so every
// entry of y adds the element contributions in the order
// ElementRestriction::MultTranspose uses, and the products are those of
// BatchedLinAlg on the host: the result is the same as that of the unfused
// path.
//
// Returns false when this path does not apply.
static bool FusedElementMult(const ElementRestriction *er,
                             const FiniteElementSpace &fes, int ne,
                             const Vector &ea_data, bool transpose, bool atomic,
                             const Vector &x, Vector &ye, Vector &y)
{
   constexpr int MAX_VDOFS = 384;
   if (er == nullptr) { return false; }
   const int nd = fes.GetTypicalFE()->GetDof();
   const int vd = fes.GetVDim();
   const int n = nd * vd;
   const int ndofs = fes.GetNDofs();
   const bool t = (fes.GetOrdering() == Ordering::byVDIM);

   if (Device::Allows(Backend::CUDA | Backend::HIP | Backend::RAJA_CUDA |
                      Backend::RAJA_HIP))
   {
      namespace bg = internal::batched_gemv;
      if (n > 128 || BatchedLinAlg::GetActiveBackend() == BatchedLinAlg::MAGMA)
      {
         return false;
      }
      const bg::GemvRestrictionMap map{er->GatherMap().Read(), nd, ndofs, vd,
               t};
      // Mult applies A_e^T (Op::T), MultTranspose applies A_e.
      if (atomic)
      {
         y.UseDevice(true);
         y = 0.0;
         const bg::GemvRestrictionIO io{map, x.Read(), y.ReadWrite()};
         return bg::DeviceGemvIO(!transpose, n, n, ne, ea_data.Read(), io);
      }
      const bg::GemvGatherIO io{map, x.Read(), ye.Write()};
      if (!bg::DeviceGemvIO(!transpose, n, n, ne, ea_data.Read(), io))
      {
         return false;
      }
      er->MultTranspose(ye, y);
      return true;
   }
   if (Device::Allows(Backend::DEVICE_MASK) || n > MAX_VDOFS) { return false; }

   auto d_gm = er->GatherMap().Read();
   auto d_A = Reshape(ea_data.Read(), n, n, ne);
   auto d_x = Reshape(x.Read(), t ? vd : ndofs, t ? ndofs : vd);
   y.UseDevice(true);
   y = 0.0;
   auto d_y = Reshape(y.ReadWrite(), t ? vd : ndofs, t ? ndofs : vd);

   mfem::forall(ne, [=] MFEM_HOST_DEVICE (int e)
   {
      // Gather: x_e(k + c*nd) is component c of the k-th dof of element e.
      real_t x_e[MAX_VDOFS], y_e[MAX_VDOFS];
      for (int k = 0; k < nd; k++)
      {
         const int g = d_gm[k + nd*e];
         const int l = (g >= 0) ? g : -1 - g;
         const real_t s = (g >= 0) ? 1.0 : -1.0;
         for (int c = 0; c < vd; c++)
         {
            x_e[k + c*nd] = s * d_x(t ? c : l, t ? l : c);
         }
      }
      if (transpose)
      {
         // MultTranspose: y_e = A_e x_e as a sum of columns (as in the host
         // gemv).
         for (int i = 0; i < n; i++) { y_e[i] = 0.0; }
         for (int j = 0; j < n; j++)
         {
            const real_t x_j = x_e[j];
            const real_t *A_j = &d_A(0, j, e);
            for (int i = 0; i < n; i++) { y_e[i] += A_j[i] * x_j; }
         }
      }
      else
      {
         // Mult: y_e = A_e^T x_e, one dot product per column with four partial
         // sums (as in the host gemv).
         for (int i = 0; i < n; i++)
         {
            const real_t *A_i = &d_A(0, i, e);
            real_t sum[4] = {0.0, 0.0, 0.0, 0.0};
            int j = 0;
            for (; j + 4 <= n; j += 4)
            {
               for (int s = 0; s < 4; s++)
               {
                  sum[s] += A_i[j + s] * x_e[j + s];
               }
            }
            real_t dot = (sum[0] + sum[1]) + (sum[2] + sum[3]);
            for (; j < n; j++) { dot += A_i[j] * x_e[j]; }
            y_e[i] = dot;
         }
      }
      // Scatter: add into y in element order.
      for (int k = 0; k < nd; k++)
      {
         const int g = d_gm[k + nd*e];
         const int l = (g >= 0) ? g : -1 - g;
         const real_t s = (g >= 0) ? 1.0 : -1.0;
         for (int c = 0; c < vd; c++)
         {
            AtomicAdd(d_y(t ? c : l, t ? l : c), s * y_e[k + c*nd]);
         }
      }
   });
   return true;
}

void EANonlinearFormExtension::EAGradient::Mult(const Vector &x,
                                                Vector &y) const
{
   MFEM_PERF_SCOPE("EANonlinearFormExtension::EAGradient::Mult");
   if (ext.UsesNodeBlocks()) { ext.node_blocks.Mult(x, y, false); return; }
   if (FusedElementMult(dynamic_cast<const ElementRestriction*>(ext.elemR),
                        ext.fes, ext.ne, ext.ea_data, false,
                        ext.nlf->GetAtomicElementSums(), x, ext.ye, y))
   {
      return;
   }
   ext.elemR->Mult(x, ext.xe);
   MFEM_PERF_BEGIN("EANonlinearFormExtension::EAGradient::Mult::MatVecMult");
   ElementMult(BatchedLinAlg::Op::T);
   MFEM_PERF_END("EANonlinearFormExtension::EAGradient::Mult::MatVecMult");
   ext.elemR->MultTranspose(ext.ye, y);
}

void EANonlinearFormExtension::EAGradient::MultTranspose(const Vector &x,
                                                         Vector &y) const
{
   MFEM_PERF_SCOPE("EANonlinearFormExtension::EAGradient::MultTranspose");
   if (ext.UsesNodeBlocks()) { ext.node_blocks.Mult(x, y, true); return; }
   if (FusedElementMult(dynamic_cast<const ElementRestriction*>(ext.elemR),
                        ext.fes, ext.ne, ext.ea_data, true,
                        ext.nlf->GetAtomicElementSums(), x, ext.ye, y))
   {
      return;
   }
   ext.elemR->Mult(x, ext.xe);
   MFEM_PERF_BEGIN("EANonlinearFormExtension::EAGradient::MultTranspose::MatVecMult");
   ElementMult(BatchedLinAlg::Op::N);
   MFEM_PERF_END("EANonlinearFormExtension::EAGradient::MultTranspose::MatVecMult");
   ext.elemR->MultTranspose(ext.ye, y);
}

void EANonlinearFormExtension::EAGradient::AssembleDiagonal(Vector &diag) const
{
   MFEM_ASSERT(diag.Size() == Height(),
               "Vector for holding diagonal has wrong size!");
   if (ext.UsesNodeBlocks()) { ext.node_blocks.GetDiagonal(diag); return; }
   ext.ye = 0.0;

   // Apply the Element Matrices
   const int NDOFS = ext.elemDofs;
   auto Y = Reshape(ext.ye.ReadWrite(), NDOFS, ext.ne);
   auto A = Reshape(ext.ea_data.Read(), NDOFS, NDOFS, ext.ne);
   MFEM_FORALL(glob_j, ext.ne * NDOFS,
   {
      const int e = glob_j / NDOFS;
      const int j = glob_j % NDOFS;
      Y(j, e) += A(j, j, e);
   });

   ext.elemR->MultTranspose(ext.ye, diag);
}

void EANonlinearFormExtension::EAGradient::Update()
{
   height = width = ext.Height();
   ext.node_blocks_setup = false;
}

void EANonlinearFormExtension::Update()
{
   PANonlinearFormExtension::Update();
   ne = fes.GetMesh()->GetNE();
   elemDofs = fes.GetTypicalFE()->GetDof() * fes.GetTypicalFE()->GetDim();
   ea_data.SetSize(ne * elemDofs * elemDofs, Device::GetMemoryType());
   ea_data.UseDevice(true);
   eaGrad.Update();
}

Operator &EANonlinearFormExtension::GetGradient(const Vector &x) const
{
   ea_data = 0.0;
   eaGrad.AssembleGrad(x);
   return eaGrad;
}

FANonlinearFormExtension::FANonlinearFormExtension(const NonlinearForm *nlf,
                                                   const ElementDofOrdering edf_):
   EANonlinearFormExtension(nlf, edf_), faGrad(*this)
{ }

FANonlinearFormExtension::FAGradient::FAGradient(const FANonlinearFormExtension
                                                 &e):
   Operator(e.Height()), ext(e)
{ }

void FANonlinearFormExtension::FAGradient::AssembleGrad(const Vector &g)
{
   ext.EANonlinearFormExtension::GetGradient(g);
   int width = ext.fes.GetVSize();
   int height = ext.fes.GetVSize();
   if (ext.mat) // We reuse the sparse matrix memory
   {
      const ElementRestriction &rest =
         static_cast<const ElementRestriction&>(*ext.elemR);
      rest.FillJAndData(ext.ea_data, *ext.mat);
   }
   else // We create, compute the sparsity, and fill the sparse matrix
   {
      ext.mat = new SparseMatrix(height, width, 0);
      const ElementRestriction &rest =
         static_cast<const ElementRestriction&>(*ext.elemR);
      rest.FillSparseMatrix(ext.ea_data, *ext.mat);
   }


}

void FANonlinearFormExtension::FAGradient::Mult(const Vector &x,
                                                Vector &y) const
{
   MFEM_PERF_SCOPE("FANonlinearFormExtension::FAGradient::Mult");
   // not certain this is the behavior we want but...
   y = 0.0;
   ext.mat->Mult(x, y);
}

// Apply the transpose of the fully-assembled gradient operator by delegating
// to the underlying SparseMatrix's MultTranspose. This handles non-symmetric
// tangent stiffness correctly since the stored sparse matrix preserves all
// off-diagonal asymmetry from the assembled element matrices.
void FANonlinearFormExtension::FAGradient::MultTranspose(const Vector &x,
                                                         Vector &y) const
{
   MFEM_PERF_SCOPE("FANonlinearFormExtension::FAGradient::MultTranspose");
   y = 0.0;
   ext.mat->MultTranspose(x, y);
}

void FANonlinearFormExtension::FAGradient::AssembleDiagonal(Vector &diag) const
{
   MFEM_ASSERT(diag.Size() == Height(),
               "Vector for holding diagonal has wrong size!");
   // not certain this is the behavior we want but...
   diag = 0.0;
   ext.mat->AssembleDiagonal(diag);
}

void FANonlinearFormExtension::FAGradient::Update()
{
   height = width = ext.Height();
}

Operator &FANonlinearFormExtension::GetGradient(const Vector &x) const
{
   faGrad.AssembleGrad(x);
   return faGrad;
}

SparseMatrix &FANonlinearFormExtension::GetGradientMatrix(const Vector &x) const
{
   faGrad.AssembleGrad(x);
   return *mat;
}

MFNonlinearFormExtension::MFNonlinearFormExtension(const NonlinearForm *form,
                                                   const ElementDofOrdering edf_):
   NonlinearFormExtension(form), fes(*form->FESpace()), edf(edf_)
{
   elem_restrict_lex = fes.GetElementRestriction(edf);
   if (elem_restrict_lex) // replace with a check for not identity
      if (!DeviceCanUseCeed())
      {
         const ElementDofOrdering ordering = ElementDofOrdering::LEXICOGRAPHIC;
         elem_restrict_lex = fes.GetElementRestriction(ordering);
         if (elem_restrict_lex) // replace with a check for not identity
         {
            localX.SetSize(elem_restrict_lex->Height(), Device::GetMemoryType());
            localY.SetSize(elem_restrict_lex->Height(), Device::GetMemoryType());
            localY.UseDevice(true); // ensure 'localY = 0.0' is done on device
         }
      }
}

void MFNonlinearFormExtension::Assemble()
{
   const Array<NonlinearFormIntegrator*> &integrators = *nlf->GetDNFI();
   const int Ni = integrators.Size();
   for (int i = 0; i < Ni; ++i)
   {
      integrators[i]->AssembleMF(fes);
   }
}

void MFNonlinearFormExtension::Mult(const Vector &x, Vector &y) const
{
   const Array<NonlinearFormIntegrator*> &integrators = *nlf->GetDNFI();
   const int iSz = integrators.Size();
   // replace the check 'elem_restrict_lex' with a check for not identity
   if (elem_restrict_lex && !DeviceCanUseCeed())
   {
      elem_restrict_lex->Mult(x, localX);
      localY = 0.0;
      for (int i = 0; i < iSz; ++i)
      {
         integrators[i]->AddMultMF(localX, localY);
      }
      elem_restrict_lex->MultTranspose(localY, y);
   }
   else
   {
      y.UseDevice(true); // typically this is a large vector, so store on device
      y = 0.0;
      for (int i = 0; i < iSz; ++i)
      {
         integrators[i]->AddMultMF(x, y);
      }
   }
}

void MFNonlinearFormExtension::Update()
{
   height = width = fes.GetVSize();
   elem_restrict_lex = fes.GetElementRestriction(edf);
   if (elem_restrict_lex) // replace with a check for not identity
   {
      localX.SetSize(elem_restrict_lex->Height(), Device::GetMemoryType());
      localY.SetSize(elem_restrict_lex->Height(), Device::GetMemoryType());
   }
}

} // namespace mfem