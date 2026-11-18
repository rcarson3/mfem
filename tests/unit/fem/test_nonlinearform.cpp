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

using namespace mfem;

TEST_CASE("NonlinearForm Boundary Integrator", "[NonlinearForm]")
{
   // See problem description in ex27.

   Mesh mesh("./data/holes.mesh", 1, 1);
   H1_FECollection fec(1, mesh.Dimension());
   FiniteElementSpace fespace(&mesh, &fec);

   Array<int> nbc_bdr(mesh.bdr_attributes.Max());
   Array<int> rbc_bdr(mesh.bdr_attributes.Max());
   Array<int> dbc_bdr(mesh.bdr_attributes.Max());
   nbc_bdr = 0; nbc_bdr[0] = 1;
   rbc_bdr = 0; rbc_bdr[1] = 1;
   dbc_bdr = 0; dbc_bdr[2] = 1;

   Array<int> ess_tdof_list(0);
   fespace.GetEssentialTrueDofs(dbc_bdr, ess_tdof_list);

   // See defaults in ex27.
   ConstantCoefficient matCoef(1.0);
   ConstantCoefficient dbcCoef(0.0);
   ConstantCoefficient nbcCoef(1.0);
   ConstantCoefficient rbcACoef(1.0);
   ConstantCoefficient rbcBCoef(1.0);
   ProductCoefficient m_nbcCoef(matCoef, nbcCoef);
   ProductCoefficient m_rbcACoef(matCoef, rbcACoef);
   ProductCoefficient m_rbcBCoef(matCoef, rbcBCoef);

   GridFunction u1(&fespace), u2(&fespace);
   u1 = 0.0;
   u2 = 0.0;
   u1.ProjectBdrCoefficient(dbcCoef, dbc_bdr);
   u2.ProjectBdrCoefficient(dbcCoef, dbc_bdr);

   LinearForm b(&fespace);
   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(m_nbcCoef), nbc_bdr);
   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(m_rbcBCoef), rbc_bdr);
   b.Assemble();

   // Solve as a linear problem.
   {
      BilinearForm a(&fespace);
      a.AddDomainIntegrator(new DiffusionIntegrator(matCoef));
      a.AddBoundaryIntegrator(new MassIntegrator(m_rbcACoef), rbc_bdr);
      a.Assemble();

      OperatorPtr A;
      Vector B, X;
      a.FormLinearSystem(ess_tdof_list, u1, b, A, X, B);
      GSSmoother M((SparseMatrix&)(*A));
      PCG(*A, M, B, X, 1, 500, 1e-12, 0.0);
      a.RecoverFEMSolution(X, b, u1);
   }

   // Solve as a nonlinear problem.
   {
      NonlinearForm a_nf(&fespace);
      a_nf.AddDomainIntegrator(new DiffusionIntegrator(matCoef));
      a_nf.AddBoundaryIntegrator(new MassIntegrator(m_rbcACoef), rbc_bdr);
      a_nf.SetEssentialTrueDofs(ess_tdof_list);

      IterativeSolver::PrintLevel print;
      print.Iterations();
      CGSolver cg;
      cg.SetPrintLevel(print);
      cg.SetMaxIter(100);
      cg.SetRelTol(1e-12); cg.SetAbsTol(0.0);

      NewtonSolver newton;
      newton.iterative_mode = false;
      newton.SetSolver(cg);
      newton.SetOperator(a_nf);
      newton.SetPrintLevel(print);
      newton.SetRelTol(1e-14); newton.SetAbsTol(0.0);
      newton.SetMaxIter(1);

      newton.Mult(b, u2);
   }

   u2 -= u1;
   REQUIRE(u2.Norml2() == MFEM_Approx(0.0, 1e-5));
}

#ifdef MFEM_USE_MPI

namespace
{

// VectorConvectionNLFIntegrator with an element-assembled gradient built from
// its element gradients, so that full (FA) assembly can be compared with the
// legacy assembly of the same, non-symmetric, element matrices.
class EAVectorConvectionNLFIntegrator : public VectorConvectionNLFIntegrator
{
public:
   void AssembleGradEA(const Vector &x, const FiniteElementSpace &fes,
                       Vector &ea_data) override
   {
      const int ne = fes.GetNE();
      const int n = fes.GetTypicalFE()->GetDof() * fes.GetVDim();
      const real_t *h_x = x.HostRead();
      real_t *h_ea = ea_data.HostReadWrite();
      DenseMatrix elmat;
      for (int e = 0; e < ne; e++)
      {
         // E-vector layout: the dofs of each component, component by component,
         // which is also the order of the element vdofs.
         Vector el_x(const_cast<real_t*>(h_x) + e*n, n);
         ElementTransformation *T = fes.GetElementTransformation(e);
         AssembleElementGrad(*fes.GetFE(e), *T, el_x, elmat);
         // ea_data(j, i, e) holds the entry of row (test dof) i and column
         // (trial dof) j.
         for (int i = 0; i < n; i++)
         {
            for (int j = 0; j < n; j++)
            {
               h_ea[j + n*(i + n*e)] += elmat(i, j);
            }
         }
      }
   }
};

}

TEST_CASE("ParNonlinearForm full and element assembly of vector gradients",
          "[ParNonlinearForm][Parallel][GPU]")
{
   const auto order = GENERATE(1, 2);
   const auto ordering = GENERATE(Ordering::byNODES, Ordering::byVDIM);
   const bool atomic = GENERATE(false, true);
   CAPTURE(order, ordering, atomic);

   Mesh serial_mesh = Mesh::MakeCartesian3D(3, 3, 3, Element::HEXAHEDRON);
   ParMesh mesh(MPI_COMM_WORLD, serial_mesh);
   const int dim = mesh.Dimension();
   H1_FECollection fec(order, dim);
   ParFiniteElementSpace fes(&mesh, &fec, dim, ordering);

   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 0;
   ess_bdr[0] = 1;
   Array<int> ess_tdofs;
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdofs);

   ParNonlinearForm legacy(&fes), full(&fes), element(&fes);
   legacy.AddDomainIntegrator(new EAVectorConvectionNLFIntegrator);
   full.AddDomainIntegrator(new EAVectorConvectionNLFIntegrator);
   element.AddDomainIntegrator(new EAVectorConvectionNLFIntegrator);
   full.SetAssemblyLevel(AssemblyLevel::FULL, ElementDofOrdering::NATIVE);
   element.SetAssemblyLevel(AssemblyLevel::ELEMENT, ElementDofOrdering::NATIVE);
   element.UseAtomicElementSums(atomic);
   legacy.SetEssentialTrueDofs(ess_tdofs);
   full.SetEssentialTrueDofs(ess_tdofs);
   element.SetEssentialTrueDofs(ess_tdofs);

   Vector x(fes.GetTrueVSize());
   x.Randomize(1);
   auto *A_legacy = dynamic_cast<HypreParMatrix*>(&legacy.GetGradient(x));
   auto *A_full = dynamic_cast<HypreParMatrix*>(&full.GetGradient(x));
   REQUIRE(A_legacy != nullptr);
   REQUIRE(A_full != nullptr);

   Vector v(fes.GetTrueVSize()), y_legacy(v.Size()), y_full(v.Size());
   v.Randomize(2);
   A_legacy->Mult(v, y_legacy);
   A_full->Mult(v, y_full);
   y_full -= y_legacy;
   const real_t scale = GlobalLpNorm(infinity(), y_legacy.Normlinf(),
                                     MPI_COMM_WORLD);
   REQUIRE(GlobalLpNorm(infinity(), y_full.Normlinf(), MPI_COMM_WORLD)
           <= 1e-12 * scale);

   A_legacy->MultTranspose(v, y_legacy);
   A_full->MultTranspose(v, y_full);
   y_full -= y_legacy;
   REQUIRE(GlobalLpNorm(infinity(), y_full.Normlinf(), MPI_COMM_WORLD)
           <= 1e-12 * scale);

   // The element-assembled gradient applies the same matrix without forming it.
   Operator &A_element = element.GetGradient(x);
   Vector y_element(v.Size());
   A_legacy->Mult(v, y_legacy);
   A_element.Mult(v, y_element);
   y_element -= y_legacy;
   REQUIRE(GlobalLpNorm(infinity(), y_element.Normlinf(), MPI_COMM_WORLD)
           <= 1e-12 * scale);

   A_legacy->MultTranspose(v, y_legacy);
   A_element.MultTranspose(v, y_element);
   y_element -= y_legacy;
   REQUIRE(GlobalLpNorm(infinity(), y_element.Normlinf(), MPI_COMM_WORLD)
           <= 1e-12 * scale);
}

#endif // MFEM_USE_MPI
