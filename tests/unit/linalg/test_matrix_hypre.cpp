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
         for (const hypre_CSRMatrix *csr :
      {hypre_ParCSRMatrixDiag(h), hypre_ParCSRMatrixOffd(h)})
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

#endif // MFEM_USE_MPI

} // namespace mfem
