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

#include <map>
#include <vector>

using namespace mfem;

TEST_CASE("FA Determinism", "[PartialAssembly][GPU]")
{
   const int order = 3;
   const char *mesh_filename = "../../data/star-q3.mesh";

   Mesh mesh = Mesh::LoadFromFile(mesh_filename);

   const int dim = mesh.Dimension();

   H1_FECollection fec(order, dim);
   FiniteElementSpace fes(&mesh, &fec);

   Vector x, b_reference;

   const int ntrials = 2;
   for (int i = 0; i < ntrials; ++i)
   {
      BilinearForm a(&fes);
      a.AddDomainIntegrator(new DiffusionIntegrator);
      a.SetAssemblyLevel(AssemblyLevel::FULL);
      a.EnableSparseMatrixSorting(Device::Allows(~Backend::CPU_MASK));
      a.Assemble();
      a.Finalize();

      SparseMatrix &A = a.SpMat();
      const int n = A.Height();

      if (x.Size() == 0)
      {
         x.SetSize(n);
         x.Randomize(1);
      }

      Vector b(n);
      A.Mult(x, b);

      if (b_reference.Size() == 0)
      {
         b_reference = b;
      }
      else
      {
         b -= b_reference;
         REQUIRE(b.Normlinf() == 0.0);
      }
   }
}

// The matrix of ElementRestriction::FillSparseMatrix() against a host reference
// built element by element: the rows of dof i get the dofs j of each element in
// turn (increasing element, then increasing j), each coupling once, from the
// first element that holds both; its value sums the element matrices of all
// those elements in increasing order. With the fixed entry order the matrix
// must equal the reference entry by entry; with the default (atomic) order
// every row must hold the same entries in some order.
static void TestFixedEntryOrder(int order, int vdim, Ordering::Type ordering,
                                bool fixed)
{
   const bool fixed_before = ElementRestriction::FixedEntryOrder();
   ElementRestriction::SetFixedEntryOrder(fixed);
   Mesh mesh = Mesh::MakeCartesian3D(3, 2, 2, Element::HEXAHEDRON);
   H1_FECollection fec(order, 3);
   FiniteElementSpace fes(&mesh, &fec, vdim, ordering);
   const ElementRestriction &R = static_cast<const ElementRestriction &>(
                                    *fes.GetElementRestriction(ElementDofOrdering::NATIVE));

   const int ne = fes.GetNE();
   const int nd = fes.GetTypicalFE()->GetDof();
   const int nvd = vdim * nd;
   Vector ea(nvd * nvd * ne);
   ea.UseDevice(true);
   ea.Randomize(3);

   SparseMatrix A(fes.GetVSize(), fes.GetVSize(), 0);
   R.FillSparseMatrix(ea, A);

   // Host reference
   const int *gather = R.GatherMap().HostRead();
   const real_t *ea_h = ea.HostRead();
   auto vdof = [&](int dof, int c)
   {
      return ordering == Ordering::byVDIM ? dof * vdim + c : dof + c * fes.GetNDofs();
   };
   std::vector<std::vector<int>> cols(fes.GetVSize());
   std::vector<std::map<int, real_t>> vals(fes.GetVSize());
   for (int e = 0; e < ne; e++)
   {
      for (int i = 0; i < nd; i++)
      {
         for (int j = 0; j < nd; j++)
         {
            for (int ci = 0; ci < vdim; ci++)
            {
               const int row = vdof(gather[e * nd + i], ci);
               for (int cj = 0; cj < vdim; cj++)
               {
                  const int col = vdof(gather[e * nd + j], cj);
                  if (vals[row].count(col) == 0)
                  {
                     cols[row].push_back(col);
                     vals[row][col] = 0.0;
                  }
                  vals[row][col] += ea_h[(j + cj * nd) + nvd * (i + ci * nd)
                                         + nvd * nvd * e];
               }
            }
         }
      }
   }

   auto check = [&](const SparseMatrix &M, real_t scale)
   {
      const int *I = M.HostReadI();
      const int *J = M.HostReadJ();
      const real_t *D = M.HostReadData();
      int wrong = 0;
      for (int r = 0; r < M.Height(); r++)
      {
         REQUIRE(I[r + 1] - I[r] == (int) cols[r].size());
         std::map<int, real_t> row;
         for (int k = I[r]; k < I[r + 1]; k++)
         {
            if (fixed)
            {
               const int col = cols[r][k - I[r]];
               wrong += (J[k] != col) || (D[k] != scale * vals[r][col]);
            }
            row[J[k]] = D[k];
         }
         // Same entries, in any order
         wrong += row.size() != cols[r].size();
         for (const auto &entry : row)
         {
            wrong += (vals[r].count(entry.first) == 0) ||
                     (entry.second != scale * vals[r][entry.first]);
         }
      }
      REQUIRE(wrong == 0);
   };
   check(A, 1.0);

   // Refilling the same matrix (as each new FULL assembly does) gives the same
   // order again
   ea *= 2.0;
   R.FillJAndData(ea, A);
   check(A, 2.0);
   ElementRestriction::SetFixedEntryOrder(fixed_before);
}

TEST_CASE("FA Fixed Entry Order", "[AssemblyLevel][GPU]")
{
   const int order = GENERATE(1, 2);
   const int vdim = GENERATE(1, 3);
   const auto ordering = GENERATE(Ordering::byNODES, Ordering::byVDIM);
   const bool fixed = GENERATE(true, false);
   TestFixedEntryOrder(order, vdim, ordering, fixed);
}
