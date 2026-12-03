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

#include "mfem.hpp"
#include "unit_tests.hpp"

#include <memory>

namespace mfem
{

#ifdef MFEM_USE_MPI

TEST_CASE("HypreParMatrixWrapConstructors-SyncChecks", "[Parallel], [GPU]")
{
   const int dim = 2;
   const int n1d = 6;
   const int p = 2;
   Mesh smesh = Mesh::MakeCartesian2D(n1d, n1d, Element::QUADRILATERAL);
   ParMesh mesh(MPI_COMM_WORLD, smesh);
   smesh.Clear();

   SECTION("SquareBlockDiagWrapConstructor")
   {
      H1_FECollection fec(p, dim);
      ParFiniteElementSpace fespace(&mesh, &fec);
      ParBilinearForm a(&fespace);
      a.AddDomainIntegrator(new MassIntegrator);
      a.Assemble();
      a.Finalize();
      SparseMatrix &spmat = a.SpMat();
      const int height = spmat.Height();
      const int nnz = spmat.NumNonZeroElems();

      // Create a square block diagonal HypreParMatrix with blocks corresponding
      // to the local sparse matrices, spmat. The constructed HypreParMatrix
      // reuses the I, J and data arrays of spmat (with some exceptions).
      // The constructor will also permute the entries of its J and data arrays
      // to ensure that the diagonal entry is first in every row.
      HypreParMatrix hpmat(mesh.GetComm(),
                           fespace.GlobalVSize(),
                           fespace.GetDofOffsets(),
                           &spmat);

      // Verify that spmat's arrays are not out of sync:
      REQUIRE(spmat.GetMemoryI().CompareHostAndDevice(height+1) == 0);
      REQUIRE(spmat.GetMemoryJ().CompareHostAndDevice(nnz) == 0);
      REQUIRE(spmat.GetMemoryData().CompareHostAndDevice(nnz) == 0);
   }

   SECTION("RectangularBlockDiagWrapConstructor")
   {
      H1_FECollection fec(p, dim);
      ParFiniteElementSpace fespace(&mesh, &fec);
      ParBilinearForm a(&fespace);
      a.AddDomainIntegrator(new MassIntegrator);
      a.Assemble();
      a.Finalize();
      SparseMatrix &spmat = a.SpMat();
      const int height = spmat.Height();
      const int nnz = spmat.NumNonZeroElems();

      // Create a rectangular block diagonal HypreParMatrix with blocks
      // corresponding to the local sparse matrices, spmat. The constructed
      // HypreParMatrix reuses the I, J and data arrays of spmat (with some
      // exceptions).
      // When the row and column offsets are the same pointer, the constructor
      // will also permute the entries of its J and data arrays to ensure that
      // the diagonal entry is first in every row.
      HypreParMatrix hpmat(mesh.GetComm(),
                           fespace.GlobalVSize(), // num rows
                           fespace.GlobalVSize(), // num cols
                           fespace.GetDofOffsets(), // row offsets
                           fespace.GetDofOffsets(), // col offsets
                           &spmat);

      // Verify that spmat's arrays are not out of sync:
      REQUIRE(spmat.GetMemoryI().CompareHostAndDevice(height+1) == 0);
      REQUIRE(spmat.GetMemoryJ().CompareHostAndDevice(nnz) == 0);
      REQUIRE(spmat.GetMemoryData().CompareHostAndDevice(nnz) == 0);
   }

   SECTION("RectangularDiagOffdWrapConstructor")
   {
      H1_FECollection fec(p, dim);
      ParFiniteElementSpace fespace(&mesh, &fec);
      ParBilinearForm a(&fespace);
      a.AddDomainIntegrator(new MassIntegrator);
      a.Assemble();
      a.Finalize();
      SparseMatrix &diag = a.SpMat();
      const int height = diag.Height();
      const int nnz = diag.NumNonZeroElems();

      SparseMatrix offd(height, 0, 0); // height x 0 matrix
      HYPRE_BigInt cmap = 0;

      // Create a rectangular HypreParMatrix with diagonal blocks corresponding
      // to the local sparse matrices, diag, and zero off-diagonal block, offd.
      // The constructed HypreParMatrix reuses the I, J and data arrays of diag
      // and offd (with some exceptions).
      // When the row and column offsets are the same pointer, the constructor
      // will also permute the entries of its block diagonal's J and data arrays
      // to ensure that the diagonal entry is first in every row.
      HypreParMatrix hpmat(mesh.GetComm(),
                           fespace.GlobalVSize(), // num rows
                           fespace.GlobalVSize(), // num cols
                           fespace.GetDofOffsets(), // row offsets
                           fespace.GetDofOffsets(), // col offsets
                           &diag,
                           &offd,
                           &cmap,
                           false);

      // Verify that diag's arrays are not out of sync:
      REQUIRE(diag.GetMemoryI().CompareHostAndDevice(height+1) == 0);
      REQUIRE(diag.GetMemoryJ().CompareHostAndDevice(nnz) == 0);
      REQUIRE(diag.GetMemoryData().CompareHostAndDevice(nnz) == 0);
   }

   SECTION("BooleanRectangularBlockDiagWrapConstructor")
   {
      H1_FECollection fec(p, dim);
      ParFiniteElementSpace fespace(&mesh, &fec);
      const Table &el_dof = fespace.GetElementToDofTable();
      Table el_dof_t;
      Transpose(el_dof, el_dof_t, fespace.GetNDofs());
      Table dof_dof;
      Mult(el_dof_t, el_dof, dof_dof);
      const int height = dof_dof.Size();
      const int nnz = dof_dof.Size_of_connections();

      // Create a Boolean rectangular block diagonal HypreParMatrix with blocks
      // corresponding to the local Table dof_dof. The constructed
      // HypreParMatrix reuses the I and J arrays of dof_dof (with some
      // exceptions).
      // When the row and column offsets are the same pointer, the constructor
      // will also permute the entries of its J and data arrays to ensure that
      // the diagonal entry is first in every row.
      HypreParMatrix hpm(mesh.GetComm(),
                         fespace.GlobalVSize(), // num rows
                         fespace.GlobalVSize(), // num cols
                         fespace.GetDofOffsets(), // row offsets
                         fespace.GetDofOffsets(), // col offsets
                         &dof_dof);

      // Verify that dof_dof's arrays are not out of sync:
      REQUIRE(dof_dof.GetIMemory().CompareHostAndDevice(height+1) == 0);
      REQUIRE(dof_dof.GetJMemory().CompareHostAndDevice(nnz) == 0);
   }
}

TEST_CASE("HypreParMatrixAbsMult",  "[Parallel], [HypreParMatrixAbsMult]")
{
   int rank;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   int dim = 2;
   int ne = 4;
   for (int order = 1; order <= 3; ++order)
   {
      Mesh mesh = Mesh::MakeCartesian2D(
                     ne, ne, Element::QUADRILATERAL, 1, 1.0, 1.0);
      ParMesh *pmesh = new ParMesh(MPI_COMM_WORLD, mesh);
      mesh.Clear();
      FiniteElementCollection *hdiv_coll(new RT_FECollection(order, dim));
      FiniteElementCollection *l2_coll(new L2_FECollection(order, dim));
      ParFiniteElementSpace R_space(pmesh, hdiv_coll);
      ParFiniteElementSpace W_space(pmesh, l2_coll);

      int n = R_space.GetTrueVSize();
      int m = W_space.GetTrueVSize();
      ParMixedBilinearForm a(&R_space, &W_space);
      a.AddDomainIntegrator(new VectorFEDivergenceIntegrator);
      a.Assemble();
      a.Finalize();

      HypreParMatrix *A = a.ParallelAssemble();
      HypreParMatrix *Aabs = new HypreParMatrix(*A);

      hypre_ParCSRMatrix * AparCSR = *Aabs;
      Aabs->HypreReadWrite();

      int nnzd = AparCSR->diag->num_nonzeros;
      real_t *d_diag_data = AparCSR->diag->data;
      mfem::hypre_forall(nnzd, [=] MFEM_HOST_DEVICE (int i)
      {
         d_diag_data[i] = fabs(d_diag_data[i]);
      });

      int nnzoffd = AparCSR->offd->num_nonzeros;
      real_t *d_offd_data = AparCSR->offd->data;
      mfem::hypre_forall(nnzoffd, [=] MFEM_HOST_DEVICE (int i)
      {
         d_offd_data[i] = fabs(d_offd_data[i]);
      });

      Vector X0(n), X1(n);
      Vector Y0(m), Y1(m);

      X0.Randomize();
      Y0.Randomize(1);
      Y1.Randomize(1);
      A->AbsMult(3.4,X0,-2.3,Y0);
      Aabs->Mult(3.4,X0,-2.3,Y1);

      Y1 -= Y0;
      double error = Y1.Norml2();

      mfem::out << "Testing AbsMult:   order: " << order
                << ", error norm on rank "
                << rank << ": " << error << std::endl;

      REQUIRE(error == MFEM_Approx(0.0));

      MPI_Barrier(MPI_COMM_WORLD);

      Y0.Randomize();
      X0.Randomize(1);
      X1.Randomize(1);
      A->AbsMultTranspose(3.4,Y0,-2.3,X0);
      Aabs->MultTranspose(3.4,Y0,-2.3,X1);
      X1 -= X0;

      error = X1.Norml1();
      mfem::out << "Testing AbsMultT:  order: " << order
                << ", error norm on rank "
                << rank << ": " << error << std::endl;

      REQUIRE(error == MFEM_Approx(0.0));

      delete A;
      delete Aabs;
      delete hdiv_coll;
      delete l2_coll;
      delete pmesh;
   }
}

// A square parallel matrix with an entry on every diagonal (H1 diffusion plus
// mass on a small 3D mesh); the caller deletes it.
static HypreParMatrix *DiffusionMassMatrix(ParFiniteElementSpace &fes)
{
   ParBilinearForm a(&fes);
   a.AddDomainIntegrator(new DiffusionIntegrator);
   a.AddDomainIntegrator(new MassIntegrator);
   a.Assemble();
   a.Finalize();
   return a.ParallelAssemble();
}

// True when both blocks of A are where hypre runs its kernels
static bool InHypreMemory(const HypreParMatrix &A)
{
#if MFEM_HYPRE_VERSION >= 21800
   const hypre_ParCSRMatrix *h = A;
   return hypre_ParCSRMatrixDiag(h)->memory_location == GetHypreMemoryLocation()
          && hypre_ParCSRMatrixOffd(h)->memory_location ==
          GetHypreMemoryLocation();
#else
   return true;
#endif
}

TEST_CASE("HypreParMatrix after a host access", "[Parallel], [GPU]")
{
   Mesh smesh = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON);
   ParMesh mesh(MPI_COMM_WORLD, smesh);
   smesh.Clear();
   H1_FECollection fec(2, 3);
   ParFiniteElementSpace fes(&mesh, &fec);
   std::unique_ptr<HypreParMatrix> A(DiffusionMassMatrix(fes));

   Vector x(A->Width()), y_ref(A->Height()), y(A->Height());
   x.UseDevice(true);
   y_ref.UseDevice(true);
   y.UseDevice(true);
   x.Randomize(1);
   A->Mult(x, y_ref);

   SECTION("Mult and MultTranspose move the matrix back")
   {
      // A host access leaves the matrix on the host, where a GPU hypre would
      // run the product with device vectors.
      A->HostRead();
      A->Mult(x, y);
      REQUIRE(InHypreMemory(*A));
      y -= y_ref;
      REQUIRE(y.Normlinf() == MFEM_Approx(0.0, 1e-12 * y_ref.Normlinf()));

      A->HostRead();
      A->MultTranspose(x, y);
      REQUIRE(InHypreMemory(*A));
      y -= y_ref; // A is symmetric
      REQUIRE(y.Normlinf() == MFEM_Approx(0.0, 1e-12 * y_ref.Normlinf()));
   }

   SECTION("Products move their inputs back")
   {
      A->HostRead();
      std::unique_ptr<HypreParMatrix> AA(ParMult(A.get(), A.get()));
      REQUIRE(InHypreMemory(*A));
      A->HostRead();
      std::unique_ptr<HypreParMatrix> AtAA(RAP(A.get(), A.get()));
      REQUIRE(InHypreMemory(*A));
      A->HostRead();
      std::unique_ptr<HypreParMatrix> A2(Add(1.0, *A, 1.0, *A));
      REQUIRE(InHypreMemory(*A));
      A2->Mult(x, y);
      y.Add(-2.0, y_ref);
      REQUIRE(y.Normlinf() == MFEM_Approx(0.0, 1e-12 * y_ref.Normlinf()));
   }

   SECTION("FNorm runs where the matrix is")
   {
      // Reference: the sum of the squares of all entries, read on the host
      real_t sum = 0.0;
      {
         A->HostRead();
         const hypre_ParCSRMatrix *h = *A;
         const hypre_CSRMatrix *blocks[2] = {hypre_ParCSRMatrixDiag(h),
                                             hypre_ParCSRMatrixOffd(h)
                                            };
         for (const hypre_CSRMatrix *csr : blocks)
         {
            for (int k = 0; k < csr->num_nonzeros; k++)
            {
               sum += csr->data[k] * csr->data[k];
            }
         }
         A->HypreRead();
      }
      MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, MPI_COMM_WORLD);
      const real_t norm = A->FNorm();
      REQUIRE(norm == MFEM_Approx(std::sqrt(sum), 1e-12 * std::sqrt(sum)));
      REQUIRE(InHypreMemory(*A));
   }

   SECTION("GetDiag finds a diagonal entry that is not first")
   {
      Vector d_ref;
      A->GetDiag(d_ref);
      // Swap the first and the last entry of every row of the diag block
      A->HostReadWrite();
      hypre_CSRMatrix *diag = hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)*A);
      int moved = 0;
      for (int r = 0; r < diag->num_rows; r++)
      {
         const int first = diag->i[r], last = diag->i[r+1] - 1;
         if (last <= first) { continue; }
         std::swap(diag->j[first], diag->j[last]);
         std::swap(diag->data[first], diag->data[last]);
         moved++;
      }
      REQUIRE(moved == diag->num_rows);
      Vector d;
      A->GetDiag(d);
      REQUIRE(InHypreMemory(*A));
      d -= d_ref;
      REQUIRE(d.Normlinf() == 0.0);
   }

   SECTION("Solvers and smoothers move the matrix back")
   {
      // Set up and apply each preconditioner on a matrix that a host access
      // left on the host. Reference: the same preconditioner applied with the
      // matrix in hypre's memory.
      const Vector &b = y_ref;
      Vector z(A->Height()), z_ref(A->Height()), r(A->Height());
      z.UseDevice(true);
      z_ref.UseDevice(true);
      r.UseDevice(true);

      A->HostRead();
      HypreBoomerAMG amg(*A);
      amg.SetPrintLevel(0);
      amg.Mult(b, z_ref); // Setup() and Mult() after the host access
      REQUIRE(InHypreMemory(*A));
      A->Mult(z_ref, r);
      r -= b;
      REQUIRE(r.Norml2() < 0.5 * b.Norml2()); // one V-cycle reduces it
      A->HostRead();
      amg.Mult(b, z);
      REQUIRE(InHypreMemory(*A));
      z -= z_ref;
      REQUIRE(z.Normlinf() == MFEM_Approx(0.0, 1e-12 * z_ref.Normlinf()));

      A->HostRead();
      HypreSmoother jacobi(*A, HypreSmoother::Jacobi); // SetOperator()
      REQUIRE(InHypreMemory(*A));
      jacobi.Mult(b, z_ref);
      A->HostRead();
      jacobi.Mult(b, z);
      REQUIRE(InHypreMemory(*A));
      z -= z_ref;
      REQUIRE(z.Normlinf() == MFEM_Approx(0.0, 1e-12 * z_ref.Normlinf()));
   }
}

TEST_CASE("ParMult keeps the diagonal entry first", "[Parallel], [GPU]")
{
   Mesh smesh = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON);
   ParMesh mesh(MPI_COMM_WORLD, smesh);
   smesh.Clear();
   H1_FECollection fec(1, 3);
   ParFiniteElementSpace fes(&mesh, &fec);
   std::unique_ptr<HypreParMatrix> A(DiffusionMassMatrix(fes));
   std::unique_ptr<HypreParMatrix> AA(ParMult(A.get(), A.get()));

   AA->HostRead();
   const hypre_CSRMatrix *diag = hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix *)*AA);
   int not_first = 0;
   for (int r = 0; r < diag->num_rows; r++)
   {
      not_first += (diag->j[diag->i[r]] != r);
   }
   AA->HypreRead();
   REQUIRE(not_first == 0);
}

// Count the entries in which the blocks and the off-diagonal column maps of A
// and B differ (structure and values compared exactly), read on the host.
static int CountDifferences(HypreParMatrix &A, HypreParMatrix &B)
{
   A.HostRead();
   B.HostRead();
   const hypre_ParCSRMatrix *a = A, *b = B;
   int diffs = 0;
   for (int blk = 0; blk < 2; blk++)
   {
      const hypre_CSRMatrix *ca = blk ? hypre_ParCSRMatrixOffd(a)
                                  : hypre_ParCSRMatrixDiag(a);
      const hypre_CSRMatrix *cb = blk ? hypre_ParCSRMatrixOffd(b)
                                  : hypre_ParCSRMatrixDiag(b);
      if (ca->num_rows != cb->num_rows || ca->num_cols != cb->num_cols ||
          ca->num_nonzeros != cb->num_nonzeros)
      {
         diffs++;
         continue;
      }
      for (int r = 0; r <= ca->num_rows; r++) { diffs += (ca->i[r] != cb->i[r]); }
      for (int k = 0; k < ca->num_nonzeros; k++)
      {
         diffs += (ca->j[k] != cb->j[k]) || (ca->data[k] != cb->data[k]);
      }
   }
   const int ncols_offd = hypre_CSRMatrixNumCols(hypre_ParCSRMatrixOffd(a));
   if (ncols_offd == hypre_CSRMatrixNumCols(hypre_ParCSRMatrixOffd(b)))
   {
      for (int c = 0; c < ncols_offd; c++)
      {
         diffs += (hypre_ParCSRMatrixColMapOffd(a)[c] !=
                   hypre_ParCSRMatrixColMapOffd(b)[c]);
      }
   }
   A.HypreRead();
   B.HypreRead();
   MPI_Allreduce(MPI_IN_PLACE, &diffs, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
   return diffs;
}

// The host elimination of hypre_parcsr.cpp: the reference for the eliminations
// of HypreParMatrix, which run on the device when hypre does.
static HypreParMatrix *HostEliminateAAe(HypreParMatrix &A,
                                        const Array<int> &list,
                                        int ignore_rows)
{
   Array<HYPRE_Int> sorted(list.Size());
   for (int i = 0; i < list.Size(); i++) { sorted[i] = list[i]; }
   sorted.Sort();
   hypre_ParCSRMatrix *Ae;
   A.HostReadWrite();
   internal::hypre_ParCSRMatrixEliminateAAe(A, &Ae, sorted.Size(),
                                            sorted.GetData(), ignore_rows);
   A.HypreRead();
   return new HypreParMatrix(Ae, true);
}

TEST_CASE("HypreParMatrix eliminations match the host", "[Parallel], [GPU]")
{
   const int order = GENERATE(1, 2);
   const int vdim = GENERATE(1, 3);
   CAPTURE(order, vdim);

   Mesh smesh = Mesh::MakeCartesian3D(4, 3, 3, Element::HEXAHEDRON);
   ParMesh mesh(MPI_COMM_WORLD, smesh);
   smesh.Clear();
   H1_FECollection fec(order, 3);
   ParFiniteElementSpace fes(&mesh, &fec, vdim, Ordering::byVDIM);

   // Diffusion, mass and convection: different values in A(i,j) and A(j,i)
   real_t velocity_data[3] = {1.0, -0.5, 0.25};
   Vector velocity(velocity_data, 3);
   VectorConstantCoefficient vel(velocity);
   ConstantCoefficient lambda(1.0), mu(2.0);
   auto assemble = [&](int skip_zeros)
   {
      ParBilinearForm a(&fes);
      if (vdim == 1)
      {
         a.AddDomainIntegrator(new DiffusionIntegrator);
         a.AddDomainIntegrator(new MassIntegrator);
         a.AddDomainIntegrator(new ConvectionIntegrator(vel));
      }
      else
      {
         a.AddDomainIntegrator(new VectorDiffusionIntegrator(vdim));
         a.AddDomainIntegrator(new VectorMassIntegrator);
         a.AddDomainIntegrator(new ElasticityIntegrator(lambda, mu));
      }
      a.Assemble();
      a.Finalize(skip_zeros);
      return a.ParallelAssemble();
   };
   // Without its zero entries, the vector matrix is not structurally symmetric
   std::unique_ptr<HypreParMatrix> A0(assemble(1));

   // Two of the six faces, listed backwards (not sorted)
   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 0;
   ess_bdr[0] = 1;
   ess_bdr[4] = 1;
   Array<int> sorted_list, list;
   fes.GetEssentialTrueDofs(ess_bdr, sorted_list);
   list.SetSize(sorted_list.Size());
   for (int i = 0; i < list.Size(); i++)
   {
      list[i] = sorted_list[list.Size() - 1 - i];
   }

   Vector x(A0->Width()), y0(A0->Height()), y(A0->Height()), ye(A0->Height());
   x.UseDevice(true);
   y0.UseDevice(true);
   y.UseDevice(true);
   ye.UseDevice(true);
   x.Randomize(1);
   A0->Mult(x, y0);

   SECTION("EliminateRowsCols")
   {
      HypreParMatrix A(*A0), A_ref(*A0);
      std::unique_ptr<HypreParMatrix> Ae(A.EliminateRowsCols(list));
      std::unique_ptr<HypreParMatrix> Ae_ref(HostEliminateAAe(A_ref, list, 0));
      REQUIRE(CountDifferences(A, A_ref) == 0);
      REQUIRE(CountDifferences(*Ae, *Ae_ref) == 0);
      // A + Ae is the matrix before the elimination
      A.Mult(x, y);
      Ae->Mult(x, ye);
      y += ye;
      y -= y0;
      REQUIRE(y.Normlinf() == MFEM_Approx(0.0, 1e-12 * y0.Normlinf()));
   }

   SECTION("EliminateCols")
   {
      HypreParMatrix A(*A0), A_ref(*A0);
      std::unique_ptr<HypreParMatrix> Ae(A.EliminateCols(list));
      std::unique_ptr<HypreParMatrix> Ae_ref(HostEliminateAAe(A_ref, list, 1));
      REQUIRE(CountDifferences(A, A_ref) == 0);
      REQUIRE(CountDifferences(*Ae, *Ae_ref) == 0);
      A.Mult(x, y);
      Ae->Mult(x, ye);
      y += ye;
      y -= y0;
      REQUIRE(y.Normlinf() == MFEM_Approx(0.0, 1e-12 * y0.Normlinf()));
   }

   SECTION("EliminateRows")
   {
      HypreParMatrix A(*A0), A_ref(*A0);
      A.EliminateRows(list);
      Array<HYPRE_Int> sorted(sorted_list.Size());
      for (int i = 0; i < sorted.Size(); i++) { sorted[i] = sorted_list[i]; }
      A_ref.HostReadWrite();
      internal::hypre_ParCSRMatrixEliminateRows(A_ref, sorted.Size(),
                                                sorted.GetData());
      A_ref.HypreRead();
      REQUIRE(CountDifferences(A, A_ref) == 0);
   }

   SECTION("A list on one rank only, and empty lists")
   {
      // Rank 0 eliminates; the other ranks learn of the eliminated columns of
      // their off-diagonal blocks only through the exchange. Then no rank
      // eliminates anything: Ae is the zero matrix.
      int rank;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      Array<int> empty;
      const Array<int> *lists[2] = {(rank == 0) ? &list : &empty, &empty};
      for (int k = 0; k < 2; k++)
      {
         const Array<int> *l = lists[k];
         for (int ignore_rows = 0; ignore_rows < 2; ignore_rows++)
         {
            CAPTURE(l->Size(), ignore_rows);
            HypreParMatrix A(*A0), A_ref(*A0);
            std::unique_ptr<HypreParMatrix> Ae(ignore_rows ?
                                               A.EliminateCols(*l) :
                                               A.EliminateRowsCols(*l));
            std::unique_ptr<HypreParMatrix> Ae_ref(
               HostEliminateAAe(A_ref, *l, ignore_rows));
            REQUIRE(CountDifferences(A, A_ref) == 0);
            REQUIRE(CountDifferences(*Ae, *Ae_ref) == 0);
            if (k == 1)
            {
               REQUIRE(Ae->NNZ() == 0);
               REQUIRE(CountDifferences(A, *A0) == 0);
            }
         }
      }
   }

   SECTION("EliminateBC")
   {
      // EliminateBC shares the exchange of the eliminations: with a unit
      // diagonal it leaves the matrix of EliminateRowsCols. It finds the
      // entry (j,i) to eliminate from the entry (i,j), so it needs a
      // structurally symmetric matrix: keep the zero entries.
      std::unique_ptr<HypreParMatrix> A_sym(assemble(0));
      HypreParMatrix A(*A_sym), A_ref(*A_sym);
      A.EliminateBC(sorted_list, Operator::DIAG_ONE);
      std::unique_ptr<HypreParMatrix> Ae_ref(HostEliminateAAe(A_ref, list, 0));
      REQUIRE(CountDifferences(A, A_ref) == 0);
   }
}

// A square matrix with the row and column partitions of A: in the rows whose
// global index i has i % 2 == parity, an entry in column (i + shift) mod N
// (with N the global size) and, when i % 3 == 0, one on the diagonal. Other
// rows are empty; the shifted columns are owned by other ranks.
static HypreParMatrix *ShiftMatrix(HypreParMatrix &A, HYPRE_BigInt shift,
                                   int parity)
{
   const HYPRE_BigInt N = A.GetGlobalNumRows();
   const HYPRE_BigInt first = A.RowPart()[0];
   const int nrows = A.Height();
   Array<int> I(nrows + 1);
   Array<HYPRE_BigInt> J;
   Array<real_t> data;
   I[0] = 0;
   for (int r = 0; r < nrows; r++)
   {
      const HYPRE_BigInt i = first + r;
      if (i % 2 == parity)
      {
         J.Append((i + shift) % N);
         data.Append(1.0 + 0.1 * (real_t) i);
         if (i % 3 == 0)
         {
            J.Append(i);
            data.Append(0.3);
         }
      }
      I[r + 1] = J.Size();
   }
   HYPRE_BigInt row_part[2] = {A.RowPart()[0], A.RowPart()[1]};
   HYPRE_BigInt col_part[2] = {A.ColPart()[0], A.ColPart()[1]};
   return new HypreParMatrix(A.GetComm(), nrows, N, N, I.GetData(),
                             J.GetData(), data.GetData(), row_part, col_part);
}

TEST_CASE("AddLowMemory matches Add", "[Parallel], [GPU]")
{
   const int order = GENERATE(1, 2);
   const auto coeffs = GENERATE(std::make_pair(1.0, 1.0),
                                std::make_pair(0.7, -3.3));
   const real_t alpha = coeffs.first, beta = coeffs.second;
   CAPTURE(order, alpha, beta);

   Mesh smesh = Mesh::MakeCartesian3D(4, 3, 3, Element::HEXAHEDRON);
   ParMesh mesh(MPI_COMM_WORLD, smesh);
   smesh.Clear();
   H1_FECollection fec(order, 3);
   ParFiniteElementSpace fes(&mesh, &fec);
   std::unique_ptr<HypreParMatrix> K(DiffusionMassMatrix(fes));
   const HYPRE_BigInt N = K->GetGlobalNumRows();

   // C = alpha A + beta B, compared with Add() exactly, then applied
   auto check = [&](HypreParMatrix &A, HypreParMatrix &B)
   {
      std::unique_ptr<HypreParMatrix> C_ref(Add(alpha, A, beta, B));
      std::unique_ptr<HypreParMatrix> C(AddLowMemory(alpha, A, beta, B));
      REQUIRE(CountDifferences(*C, *C_ref) == 0);
      REQUIRE(C->NNZ() == C_ref->NNZ());

      Vector x(A.Width()), y(A.Height()), y_ref(A.Height());
      x.UseDevice(true);
      y.UseDevice(true);
      y_ref.UseDevice(true);
      x.Randomize(1);
      A.Mult(alpha, x, 0.0, y_ref);
      B.Mult(beta, x, 1.0, y_ref);
      C->Mult(x, y);
      y -= y_ref;
      REQUIRE(y.Normlinf() == MFEM_Approx(0.0, 1e-12 * y_ref.Normlinf()));
   };

   SECTION("A wider stencil: new entries and new offd columns")
   {
      std::unique_ptr<HypreParMatrix> K2(ParMult(K.get(), K.get()));
      check(*K, *K2);
      check(*K2, *K);
   }

   SECTION("Empty rows and columns owned by other ranks")
   {
      std::unique_ptr<HypreParMatrix> S0(ShiftMatrix(*K, N / 2 + 1, 0));
      std::unique_ptr<HypreParMatrix> S1(ShiftMatrix(*K, N / 3 + 2, 1));
      check(*K, *S0);
      check(*S0, *K);
      // Rows of C from A only or from B only
      check(*S0, *S1);
      // Every row of C empty in one block
      std::unique_ptr<HypreParMatrix> Z(ShiftMatrix(*K, 0, 2));
      check(*Z, *S1);
      check(*Z, *Z);
   }

   SECTION("After a host access")
   {
      std::unique_ptr<HypreParMatrix> S0(ShiftMatrix(*K, N / 2 + 1, 0));
      K->HostRead();
      S0->HostRead();
      std::unique_ptr<HypreParMatrix> C(AddLowMemory(alpha, *K, beta, *S0));
      REQUIRE(InHypreMemory(*K));
      REQUIRE(InHypreMemory(*S0));
      check(*K, *S0);
   }
}

TEST_CASE("HypreParMatrix eliminations on ranks without rows",
          "[Parallel], [GPU]")
{
   // All elements on rank 0: the other ranks own no rows and no columns
   Mesh smesh = Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON);
   Array<int> partitioning(smesh.GetNE());
   partitioning = 0;
   ParMesh mesh(MPI_COMM_WORLD, smesh, partitioning.GetData());
   smesh.Clear();
   H1_FECollection fec(1, 3);
   ParFiniteElementSpace fes(&mesh, &fec, 3, Ordering::byVDIM);
   ConstantCoefficient lambda(1.0), mu(2.0);
   ParBilinearForm a(&fes);
   a.AddDomainIntegrator(new ElasticityIntegrator(lambda, mu));
   a.Assemble();
   a.Finalize();
   std::unique_ptr<HypreParMatrix> A0(a.ParallelAssemble());

   Array<int> ess_bdr(mesh.bdr_attributes.Size() ?
                      mesh.bdr_attributes.Max() : 6);
   ess_bdr = 0;
   ess_bdr[0] = 1;
   Array<int> list;
   fes.GetEssentialTrueDofs(ess_bdr, list);

   for (int ignore_rows = 0; ignore_rows < 2; ignore_rows++)
   {
      CAPTURE(ignore_rows);
      HypreParMatrix A(*A0), A_ref(*A0);
      std::unique_ptr<HypreParMatrix> Ae(ignore_rows ? A.EliminateCols(list) :
                                         A.EliminateRowsCols(list));
      std::unique_ptr<HypreParMatrix> Ae_ref(
         HostEliminateAAe(A_ref, list, ignore_rows));
      REQUIRE(CountDifferences(A, A_ref) == 0);
      REQUIRE(CountDifferences(*Ae, *Ae_ref) == 0);
   }
   HypreParMatrix A(*A0), A_ref(*A0);
   A.EliminateRows(list);
   Array<HYPRE_Int> sorted(list.Size());
   for (int i = 0; i < sorted.Size(); i++) { sorted[i] = list[i]; }
   A_ref.HostReadWrite();
   internal::hypre_ParCSRMatrixEliminateRows(A_ref, sorted.Size(),
                                             sorted.GetData());
   A_ref.HypreRead();
   REQUIRE(CountDifferences(A, A_ref) == 0);
}

TEST_CASE("HypreParMatrix column elimination of a rectangular matrix",
          "[Parallel], [GPU]")
{
   // A constraint-like matrix: rows from a scalar order-1 space, columns from
   // a vector space (more columns than rows)
   const int order = GENERATE(1, 2);
   CAPTURE(order);

   Mesh smesh = Mesh::MakeCartesian3D(4, 3, 3, Element::HEXAHEDRON);
   ParMesh mesh(MPI_COMM_WORLD, smesh);
   smesh.Clear();
   H1_FECollection fec(order, 3), fec_test(1, 3);
   ParFiniteElementSpace fes(&mesh, &fec, 3, Ordering::byVDIM);
   ParFiniteElementSpace fes_test(&mesh, &fec_test);

   ParMixedBilinearForm b(&fes, &fes_test);
   b.AddDomainIntegrator(new VectorDivergenceIntegrator);
   b.Assemble();
   b.Finalize();
   std::unique_ptr<HypreParMatrix> B0(b.ParallelAssemble());
   REQUIRE(B0->Height() < B0->Width());

   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 0;
   ess_bdr[0] = 1;
   ess_bdr[4] = 1;
   Array<int> list;
   fes.GetEssentialTrueDofs(ess_bdr, list);

   Vector x(B0->Width()), y0(B0->Height()), y(B0->Height()), ye(B0->Height());
   x.UseDevice(true);
   y0.UseDevice(true);
   y.UseDevice(true);
   ye.UseDevice(true);
   x.Randomize(1);
   B0->Mult(x, y0);

   HypreParMatrix B(*B0), B_ref(*B0);
   std::unique_ptr<HypreParMatrix> Be(B.EliminateCols(list));
   std::unique_ptr<HypreParMatrix> Be_ref(HostEliminateAAe(B_ref, list, 1));
   REQUIRE(CountDifferences(B, B_ref) == 0);
   REQUIRE(CountDifferences(*Be, *Be_ref) == 0);
   B.Mult(x, y);
   Be->Mult(x, ye);
   y += ye;
   y -= y0;
   REQUIRE(y.Normlinf() == MFEM_Approx(0.0, 1e-12 * y0.Normlinf()));
}

#endif // MFEM_USE_MPI

} // namespace mfem
