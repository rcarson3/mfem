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

// Implementations of classes FANonlinearFormExtension,
// EANonlinearFormExtension, PANonlinearFormExtension and
// MFNonlinearFormExtension.

#include "nonlinearform.hpp"
#include "restriction.hpp"
#include "ceed/interface/util.hpp"
#include "../general/forall.hpp"
#include "../linalg/densemat.hpp"
#include "../linalg/batched/batched.hpp"
#include "../linalg/batched/native_gemv.hpp"

#include <algorithm>
#include <limits>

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

namespace internal
{

/** @brief Sparse matrix of 3x3 node blocks of the local L-vector, summed from
    the element matrices of an element-assembled gradient; see
    NonlinearForm::UseNodeBlockGradient(). */
/** Block row i and block column j are nodes (scalar dofs) of a
    FiniteElementSpace of vdim 3; block (i, j) couples the 3 components of node
    j (input) to those of node i (output), and entry (c, d) of the block is
    stored at m = c + 3 d (column-major).

    The constructor builds, on the host, the block sparsity and, for every
    block, the list of element-matrix blocks that add up to it, in element
    order. Assemble() sums each block over its list in that order, one thread
    per block entry and without atomics, so the result does not depend on the
    order in which the threads run.

    The block values are stored in sliced ELLPACK order. Rows are grouped in
    slices of W = slice_width consecutive rows. Every row of slice s is padded
    to the length of the longest row in the slice, and the slice stores its
    blocks position by position: position kk of all its W rows, then position
    kk + 1, and so on. Thus the kk-th block of row i, in slice s = i / W at
    lane l = i % W, is at block position
       p = slice_offsets[s] + kk W + l,
    and entry m of that block is
       values[9 slice_offsets[s] + (9 kk + m) W + l].
    On a GPU, W = 32 (GPU_SLICE_WIDTH), so that consecutive threads, one per
    row, read consecutive values; this is only a choice for fast memory access
    and does not depend on the warp size. On the host, W = 1, which is block
    CSR. Padding positions have column -1 and zero values. */
class NodeBlockMatrix : public Operator
{
public:
   /// Build the block structure of the space @a fes with restriction @a er.
   NodeBlockMatrix(const FiniteElementSpace &fes, const ElementRestriction &er);

   /// Sum the blocks from the element matrices @a ea_data(trial, test, elem).
   void Assemble(const Vector &ea_data);

   /// y = A x; @a x and @a y are L-vectors.
   void Mult(const Vector &x, Vector &y) const override
   { Apply(x, y, false); }

   /// y = A^T x; @a x and @a y are L-vectors.
   void MultTranspose(const Vector &x, Vector &y) const override
   { Apply(x, y, true); }

   /// The diagonal of the matrix, as an L-vector.
   void AssembleDiagonal(Vector &diag) const override;

   /// y = A x, or y = A^T x if @a transpose. (Public only because CUDA does
   /// not allow device lambdas in private member functions.)
   void Apply(const Vector &x, Vector &y, bool transpose) const;

   /// Slice width W on a GPU: consecutive threads read consecutive values.
   static constexpr int GPU_SLICE_WIDTH = 32;

private:
   int nnodes;          ///< Number of nodes (block rows and columns).
   int nd;              ///< Nodes per element.
   bool by_vdim;        ///< L-vectors ordered by vdim (3 i + c) or by nodes.
   int slice_width = 1; ///< W, see the class documentation.

   // Assemble(): the contributions to block k (in block CSR order) are
   // entries contrib_offsets[k] to contrib_offsets[k + 1] - 1 of
   // contrib_elem (the element) and contrib_pair (test node a + nd * trial
   // node b within the element); value_base[k] is the index in #values of
   // entry 0 of block k.
   Array<int> contrib_offsets, contrib_elem, contrib_pair, value_base;

   // Apply(): sliced ELLPACK structure (see the class documentation):
   // slice_offsets (number of slices + 1, in block positions), and for each
   // block position its column node (-1 for padding) and the value base of
   // the transposed block (block (j, i) for the block (i, j) there).
   Array<int> slice_offsets, sell_col, sell_transposed_base;

   /// Value base of each row's diagonal block, -1 for a node of no element.
   Array<int> diag_value_base;

   /// The block values, sliced ELLPACK order.
   Vector values;
};

namespace
{

/// Block position (index of sell_col) of the block at position @a kk of row
/// @a i, see the NodeBlockMatrix documentation.
MFEM_HOST_DEVICE inline int SellPosition(const int *slice_offsets,
                                         const int slice_width, const int i,
                                         const int kk)
{
   const int s = i / slice_width, lane = i % slice_width;
   return slice_offsets[s] + kk * slice_width + lane;
}

/// Index in NodeBlockMatrix::values of entry 0 of the block at position @a kk
/// of row @a i; entry m is at that index + m * @a slice_width.
MFEM_HOST_DEVICE inline int SellValueBase(const int *slice_offsets,
                                          const int slice_width, const int i,
                                          const int kk)
{
   const int s = i / slice_width, lane = i % slice_width;
   return 9 * slice_offsets[s] + 9 * kk * slice_width + lane;
}

/// The node graph: row i lists, in increasing order, the nodes that share an
/// element with node i (including i itself, if i belongs to an element).
/// Built with Table products: nodes -> elements -> nodes.
void BuildNodeGraph(const int *gather_map, int nd, int ne, int nnodes,
                    Table &node_node)
{
   Table elem_node;
   elem_node.MakeI(ne);
   for (int e = 0; e < ne; e++) { elem_node.AddColumnsInRow(e, nd); }
   elem_node.MakeJ();
   for (int e = 0; e < ne; e++)
   {
      elem_node.AddConnections(e, gather_map + nd * e, nd);
   }
   elem_node.ShiftUpI();
   Table node_elem;
   Transpose(elem_node, node_elem, nnodes);
   Mult(node_elem, elem_node, node_node);
   node_node.SortRows();
}

/// Index (block CSR order) of block (i, j) in the sorted node graph.
int BlockIndex(const Table &node_node, int i, int j)
{
   const int *row = node_node.GetJ();
   const int *begin = row + node_node.GetI()[i];
   const int *end = row + node_node.GetI()[i + 1];
   return static_cast<int>(std::lower_bound(begin, end, j) - row);
}

} // anonymous namespace

NodeBlockMatrix::NodeBlockMatrix(const FiniteElementSpace &fes,
                                 const ElementRestriction &er)
   : Operator(fes.GetVSize())
{
   MFEM_VERIFY(fes.GetVDim() == 3, "the node-block gradient needs a "
               "FiniteElementSpace of vdim 3");
   nnodes = fes.GetNDofs();
   nd = fes.GetTypicalFE()->GetDof();
   by_vdim = fes.GetOrdering() == Ordering::byVDIM;
   const int ne = fes.GetNE();
   const int *gm = er.GatherMap().HostRead();
   for (int i = 0; i < nd * ne; i++)
   {
      MFEM_VERIFY(gm[i] >= 0, "the node-block gradient does not support dofs "
                  "of negative orientation");
   }

   // 1. Block sparsity, in block CSR order: the blocks of row i are those of
   //    node_node's row i, with indices I[i] to I[i + 1] - 1.
   Table node_node;
   BuildNodeGraph(gm, nd, ne, nnodes, node_node);
   const int *I = node_node.GetI(), *J = node_node.GetJ();
   const int nblocks = node_node.Size_of_connections();

   // 2. Contributions of every block, in element order: for every element e
   //    and test and trial nodes a, b of it, block (gm(a, e), gm(b, e)) gets
   //    the (a, b) block of e's matrix.
   Array<int> count(nblocks);
   count = 0;
   for (int e = 0; e < ne; e++)
   {
      for (int a = 0; a < nd; a++)
      {
         for (int b = 0; b < nd; b++)
         {
            count[BlockIndex(node_node, gm[a + nd * e], gm[b + nd * e])]++;
         }
      }
   }
   contrib_offsets.SetSize(nblocks + 1);
   contrib_offsets[0] = 0;
   for (int k = 0; k < nblocks; k++)
   {
      contrib_offsets[k + 1] = contrib_offsets[k] + count[k];
   }
   contrib_elem.SetSize(contrib_offsets[nblocks]);
   contrib_pair.SetSize(contrib_offsets[nblocks]);
   count = 0;
   for (int e = 0; e < ne; e++)
   {
      for (int a = 0; a < nd; a++)
      {
         for (int b = 0; b < nd; b++)
         {
            const int k = BlockIndex(node_node, gm[a + nd * e], gm[b + nd * e]);
            const int p = contrib_offsets[k] + count[k]++;
            contrib_elem[p] = e;
            contrib_pair[p] = a + nd * b;
         }
      }
   }

   // 3. Sliced ELLPACK layout: slice lengths, then the column, value base and
   //    transposed block of every position.
   slice_width = Device::Allows(Backend::DEVICE_MASK) ? GPU_SLICE_WIDTH : 1;
   const int nslices = (nnodes + slice_width - 1) / slice_width;
   slice_offsets.SetSize(nslices + 1);
   slice_offsets[0] = 0;
   for (int s = 0; s < nslices; s++)
   {
      int len = 0;
      for (int i = s * slice_width;
           i < std::min(nnodes, (s + 1) * slice_width); i++)
      {
         len = std::max(len, I[i + 1] - I[i]);
      }
      slice_offsets[s + 1] = slice_offsets[s] + len * slice_width;
   }
   const int npos = slice_offsets[nslices];
   MFEM_VERIFY(npos <= std::numeric_limits<int>::max() / 9,
               "too many node blocks for int indices");
   value_base.SetSize(nblocks);
   for (int i = 0; i < nnodes; i++)
   {
      for (int k = I[i]; k < I[i + 1]; k++)
      {
         value_base[k] = SellValueBase(slice_offsets.GetData(), slice_width,
                                       i, k - I[i]);
      }
   }
   sell_col.SetSize(npos);
   sell_col = -1;
   sell_transposed_base.SetSize(npos);
   sell_transposed_base = 0;
   diag_value_base.SetSize(nnodes);
   for (int i = 0; i < nnodes; i++)
   {
      for (int k = I[i]; k < I[i + 1]; k++)
      {
         const int p = SellPosition(slice_offsets.GetData(), slice_width, i,
                                    k - I[i]);
         sell_col[p] = J[k];
         sell_transposed_base[p] = value_base[BlockIndex(node_node, J[k], i)];
      }
      // A node of no element has no blocks, so no diagonal block either.
      diag_value_base[i] = (I[i] < I[i + 1]) ?
                           value_base[BlockIndex(node_node, i, i)] : -1;
   }
   values.SetSize(9 * npos, Device::GetMemoryType());
   values.UseDevice(true);
   values = 0.0; // the padding stays zero
}

void NodeBlockMatrix::Assemble(const Vector &ea_data)
{
   const int n = 3 * nd, nd_elem = nd, w = slice_width;
   const int ne = ea_data.Size() / (n * n);
   const auto d_offsets = contrib_offsets.Read();
   const auto d_elem = contrib_elem.Read();
   const auto d_pair = contrib_pair.Read();
   const auto d_base = value_base.Read();
   const auto A = Reshape(ea_data.Read(), n, n, ne);
   real_t *d_values = values.ReadWrite();
   // One thread per block entry: block k, entry (c, d) with r = c + 3 d.
   // Entry (c, d) of the block of test node a and trial node b of element e is
   // A(b + nd d, a + nd c, e), since ea_data is (trial, test, elem).
   mfem::forall(9 * value_base.Size(), [=] MFEM_HOST_DEVICE (int idx)
   {
      const int k = idx / 9, r = idx % 9, c = r % 3, d = r / 3;
      real_t sum = 0.0;
      for (int p = d_offsets[k]; p < d_offsets[k + 1]; p++)
      {
         const int a = d_pair[p] % nd_elem, b = d_pair[p] / nd_elem;
         sum += A(b + nd_elem * d, a + nd_elem * c, d_elem[p]);
      }
      d_values[d_base[k] + r * w] = sum;
   });
}

void NodeBlockMatrix::Apply(const Vector &x, Vector &y, bool transpose) const
{
   const int nn = nnodes, w = slice_width;
   const bool t = by_vdim;
   const auto d_slice = slice_offsets.Read();
   const auto d_col = sell_col.Read();
   const auto d_transposed = sell_transposed_base.Read();
   const real_t *d_values = values.Read();
   // Component c of node i is X(c, i) when ordered by vdim, X(i, c) otherwise.
   const auto X = Reshape(x.Read(), t ? 3 : nn, t ? nn : 3);
   auto Y = Reshape(y.Write(), t ? 3 : nn, t ? nn : 3);
   mfem::forall(nn, [=] MFEM_HOST_DEVICE (int i)
   {
      const int s = i / w;
      const int len = (d_slice[s + 1] - d_slice[s]) / w;
      real_t sum[3] = {0.0, 0.0, 0.0};
      for (int kk = 0; kk < len; kk++)
      {
         const int p = SellPosition(d_slice, w, i, kk);
         const int j = d_col[p];
         if (j < 0) { continue; } // padding
         real_t x_j[3];
         for (int d = 0; d < 3; d++) { x_j[d] = X(t ? d : j, t ? j : d); }
         // Block (i, j) of A^T is block (j, i) of A, transposed: entry (c, d)
         // of it is entry (d, c) of block (j, i), at m = d + 3 c.
         const int base = transpose ? d_transposed[p]
                          : SellValueBase(d_slice, w, i, kk);
         for (int c = 0; c < 3; c++)
         {
            for (int d = 0; d < 3; d++)
            {
               const int m = transpose ? d + 3 * c : c + 3 * d;
               sum[c] += d_values[base + m * w] * x_j[d];
            }
         }
      }
      for (int c = 0; c < 3; c++) { Y(t ? c : i, t ? i : c) = sum[c]; }
   });
}

void NodeBlockMatrix::AssembleDiagonal(Vector &diag) const
{
   const int nn = nnodes, w = slice_width;
   const bool t = by_vdim;
   const auto d_diag = diag_value_base.Read();
   const real_t *d_values = values.Read();
   auto D = Reshape(diag.Write(), t ? 3 : nn, t ? nn : 3);
   mfem::forall(nn, [=] MFEM_HOST_DEVICE (int i)
   {
      for (int c = 0; c < 3; c++)
      {
         // Entry (c, c) of the diagonal block, at m = c + 3 c.
         D(t ? c : i, t ? i : c) = (d_diag[i] >= 0) ?
                                   d_values[d_diag[i] + (c + 3 * c) * w] : 0.0;
      }
   });
}

} // namespace internal

EANonlinearFormExtension::EANonlinearFormExtension(const NonlinearForm *nlf,
                                                   const ElementDofOrdering edf_):
   PANonlinearFormExtension(nlf, edf_), eaGrad(*this)
{
   SetupElementData();
}

EANonlinearFormExtension::~EANonlinearFormExtension() = default;

void EANonlinearFormExtension::SetupElementData()
{
   ne = fes.GetMesh()->GetNE();
   elemDofs = fes.GetTypicalFE()->GetDof() * fes.GetVDim();
   ea_data.SetSize(ne * elemDofs * elemDofs, Device::GetMemoryType());
   ea_data.UseDevice(true);
}

bool EANonlinearFormExtension::UsesNodeBlocks() const
{
   return nlf->UsesNodeBlockGradient();
}

EANonlinearFormExtension::EAGradient::EAGradient(const EANonlinearFormExtension
                                                 &e):
   Operator(e.Height()), ext(e)
{ }

void EANonlinearFormExtension::EAGradient::AssembleGrad(const Vector &g)
{
   // GetGradient() zeroes ea_data; the integrators add into it.
   ext.elemR->Mult(g, ext.xe);
   for (int i = 0; i < ext.dnfi.Size(); ++i)
   {
      ext.dnfi[i]->AssembleGradEA(ext.xe, ext.fes, ext.ea_data);
   }
   if (ext.UsesNodeBlocks())
   {
      if (!ext.node_blocks)
      {
         const auto *er = dynamic_cast<const ElementRestriction*>(ext.elemR);
         MFEM_VERIFY(er, "the node-block gradient needs an ElementRestriction");
         ext.node_blocks.reset(new internal::NodeBlockMatrix(ext.fes, *er));
      }
      ext.node_blocks->Assemble(ext.ea_data);
   }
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

// The element-by-element gradient action without the input E-vector (path 2
// of the EANonlinearFormExtension documentation): y = R^T op(A_e) R x, with
// op(A_e) = A_e^T for Mult and A_e for MultTranspose (see ElementMult()).
// Return false, doing nothing, when the path does not apply.

// On a CUDA or HIP device: the native batched gemv kernels, with an input that
// gathers x_e from x; the products are stored in the E-vector @a ye and summed
// into y by ElementRestriction::MultTranspose(). With MAGMA as the
// BatchedLinAlg backend, the user's choice of backend is kept (path 3).
static bool FusedElementMultDevice(const ElementRestriction &er,
                                   const FiniteElementSpace &fes, int ne,
                                   const Vector &ea_data, bool transpose,
                                   const Vector &x, Vector &ye, Vector &y)
{
   namespace bg = internal::batched_gemv;
   if (!bg::DeviceGemvEnabled() ||
       BatchedLinAlg::GetActiveBackend() == BatchedLinAlg::MAGMA)
   {
      return false;
   }
   const int nd = fes.GetTypicalFE()->GetDof();
   const int n = nd * fes.GetVDim();
   const bg::GemvRestrictionMap map{er.GatherMap().Read(), nd, fes.GetNDofs(),
                                    fes.GetVDim(),
                                    fes.GetOrdering() == Ordering::byVDIM};
   const bg::GemvGatherIO io{map, x.Read(), ye.Write()};
   // DeviceGemvIO() returns false, launching nothing, for n > 128.
   if (!bg::DeviceGemvIO(!transpose, n, n, ne, ea_data.Read(), io))
   {
      return false;
   }
   er.MultTranspose(ye, y);
   return true;
}

// On the host, without OpenMP: one element after another, gather x_e, compute
// op(A_e) x_e with the host kernels of BatchedLinAlg, and add the result into
// y, without either E-vector. Every entry of y then adds its element
// contributions in element order, as ElementRestriction::MultTranspose() does,
// and the products are those of BatchedLinAlg, so the result is the same as
// that of path 3. With OpenMP the elements would run in parallel, so that order
// would be lost; path 3 is used instead.
static bool FusedElementMultHost(const ElementRestriction &er,
                                 const FiniteElementSpace &fes, int ne,
                                 const Vector &ea_data, bool transpose,
                                 const Vector &x, Vector &y)
{
   // The element vectors live on the stack: at most MAX_VDOFS entries, enough
   // for a hexahedron of order 4 with 3 components (375). Larger elements use
   // path 3.
   constexpr int MAX_VDOFS = 384;
   namespace bg = internal::batched_gemv;
   const int nd = fes.GetTypicalFE()->GetDof();
   const int n = nd * fes.GetVDim();
   if (Device::Allows(Backend::DEVICE_MASK | Backend::OMP_MASK) ||
       n > MAX_VDOFS)
   {
      return false;
   }
   const bg::GemvRestrictionMap map{er.GatherMap().Read(), nd,
                                    fes.GetNDofs(), fes.GetVDim(),
                                    fes.GetOrdering() == Ordering::byVDIM};
   const auto A = Reshape(ea_data.Read(), n, n, ne);
   const real_t *d_x = x.Read();
   y.UseDevice(true);
   y = 0.0;
   real_t *d_y = y.ReadWrite();
   const int vd = fes.GetVDim();
   // A sequential loop on the host (OpenMP and devices are excluded above).
   mfem::forall(ne, [=] MFEM_HOST_DEVICE (int e)
   {
      // Entry k + c nd of the element vectors is component c of dof k; the
      // gather map is decoded once per dof.
      real_t x_e[MAX_VDOFS], y_e[MAX_VDOFS];
      for (int k = 0; k < nd; k++)
      {
         bool plus;
         const int l = map.Dof(e, k, plus);
         for (int c = 0; c < vd; c++)
         {
            const real_t v = d_x[map.VectorIndex(l, c)];
            x_e[k + c * nd] = plus ? v : -v;
         }
      }
      if (transpose) { bg::HostGemvN(n, n, &A(0, 0, e), x_e, y_e, 1.0, 0.0); }
      else { bg::HostGemvT(n, n, &A(0, 0, e), x_e, y_e, 1.0, 0.0); }
      for (int k = 0; k < nd; k++)
      {
         bool plus;
         const int l = map.Dof(e, k, plus);
         for (int c = 0; c < vd; c++)
         {
            const real_t v = y_e[k + c * nd];
            d_y[map.VectorIndex(l, c)] += plus ? v : -v;
         }
      }
   });
   return true;
}

static bool FusedElementMult(const Operator *elem_restrict,
                             const FiniteElementSpace &fes, int ne,
                             const Vector &ea_data, bool transpose,
                             const Vector &x, Vector &ye, Vector &y)
{
   const auto *er = dynamic_cast<const ElementRestriction*>(elem_restrict);
   if (er == nullptr) { return false; }
   return FusedElementMultDevice(*er, fes, ne, ea_data, transpose, x, ye, y) ||
          FusedElementMultHost(*er, fes, ne, ea_data, transpose, x, y);
}

void EANonlinearFormExtension::EAGradient::Mult(const Vector &x,
                                                Vector &y) const
{
   MFEM_PERF_SCOPE("EANonlinearFormExtension::EAGradient::Mult");
   if (ext.UsesNodeBlocks() && ext.node_blocks)
   {
      ext.node_blocks->Mult(x, y);
      return;
   }
   if (FusedElementMult(ext.elemR, ext.fes, ext.ne, ext.ea_data, false, x,
                        ext.ye, y))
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
   if (ext.UsesNodeBlocks() && ext.node_blocks)
   {
      ext.node_blocks->MultTranspose(x, y);
      return;
   }
   if (FusedElementMult(ext.elemR, ext.fes, ext.ne, ext.ea_data, true, x,
                        ext.ye, y))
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
   if (ext.UsesNodeBlocks() && ext.node_blocks)
   {
      ext.node_blocks->AssembleDiagonal(diag);
      return;
   }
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
}

void EANonlinearFormExtension::Update()
{
   PANonlinearFormExtension::Update();
   SetupElementData();
   node_blocks.reset();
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

void FANonlinearFormExtension::Update()
{
   EANonlinearFormExtension::Update();
   // The sparsity of the matrix changes with the FE space.
   delete mat;
   mat = nullptr;
   faGrad.Update();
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