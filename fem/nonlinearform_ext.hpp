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

#ifndef NONLINEARFORM_EXT_HPP
#define NONLINEARFORM_EXT_HPP

#include "../config/config.hpp"
#include "fespace.hpp"
#include "../linalg/batched/batched.hpp"

namespace mfem
{

class NonlinearForm;
class NonlinearFormIntegrator;

/** @brief Class extending the NonlinearForm class to support the different
    AssemblyLevel%s. */
/** This class represents the action of the NonlinearForm as an L-to-L operator,
    i.e. both the input and output Vectors are L-vectors (GridFunction-size
    vectors). Essential boundary conditions are NOT applied to the action of the
    operator. */
class NonlinearFormExtension : public Operator
{
protected:
   const NonlinearForm *nlf; ///< Not owned

public:
   NonlinearFormExtension(const NonlinearForm*);

   /// Assemble at the AssemblyLevel of the subclass.
   virtual void Assemble() = 0;

   /** @brief Return the gradient as an L-to-L Operator. The input @a x must be
       an L-vector (i.e. GridFunction-size vector). */
   /** Essential boundary conditions are NOT applied to the returned operator.

       The returned gradient Operator defines the virtual method GetProlongation
       which enables support for the method FormSystemOperator to define the
       matrix-free global true-dof gradient with imposed boundary conditions. */
   virtual Operator &GetGradient(const Vector &x) const = 0;

   /// Compute the local (to the MPI rank) energy of the L-vector state @a x.
   virtual real_t GetGridFunctionEnergy(const Vector &x) const = 0;

   /// Called by NonlinearForm::Update() to reflect changes in the FE space.
   virtual void Update() = 0;
};

/// Data and methods for partially-assembled nonlinear forms
class PANonlinearFormExtension : public NonlinearFormExtension
{
private:
   class PAGradient : public Operator
   {
   protected:
      const PANonlinearFormExtension &ext;

      /// Apply the gradient through the element restriction with the single
      /// domain integrator's MultGradPARestricted, if it provides it.
      bool RestrictedMult(const Vector &x, Vector &y, bool transpose) const;

   public:
      /// Assumes that @a g is a ldof Vector.
      PAGradient(const PANonlinearFormExtension &ext);

      /// Assumes that @a x and @a y are ldof Vector%s.
      void Mult(const Vector &x, Vector &y) const override;

      /// Assumes that @a x and @a y are ldof Vector%s.
      /// Applies the transpose of the partially-assembled gradient operator.
      /// Calls AddMultTransposeGradPA on each domain integrator.
      void MultTranspose(const Vector &x, Vector &y) const override;

      /// Assumes that @a g is an ldof Vector.
      void AssembleGrad(const Vector &g);

      /// Assemble the diagonal of the gradient into the ldof Vector @a diag.
      void AssembleDiagonal(Vector &diag) const override;

      /** @brief Define the prolongation Operator for use with methods like
          FormSystemOperator. */
      const Operator *GetProlongation() const override
      {
         return ext.fes.GetProlongationMatrix();
      }

      /** @brief Called by PANonlinearFormExtension::Update to reflect changes
          in the FiniteElementSpace. */
      void Update();
   };

protected:
   mutable Vector xe, ye;
   const FiniteElementSpace &fes;
   const Array<NonlinearFormIntegrator*> &dnfi;
   const ElementDofOrdering edf;
   const Operator *elemR; // not owned
   mutable PAGradient paGrad;

public:
   PANonlinearFormExtension(const NonlinearForm *nlf,
                            const ElementDofOrdering edf = ElementDofOrdering::LEXICOGRAPHIC);

   /// Prepare the PANonlinearFormExtension for evaluation with Mult().
   /** This method must be called before the first call to Mult(), when the mesh
       coordinates are changed, or some coefficients in the integrators need to
       be re-evaluated (this is NonlinearFormIntegrator-dependent). */
   void Assemble() override;

   /// Perform the action of the PANonlinearFormExtension.
   /** Both the input, @a x, and output, @a y, vectors are L-vectors, i.e.
       GridFunction-size vectors. */
   void Mult(const Vector &x, Vector &y) const override;

   /** @brief Return the gradient as an L-to-L Operator. The input @a x must be
       an L-vector (i.e. GridFunction-size vector). */
   /** Essential boundary conditions are NOT applied to the returned operator.

       The returned gradient Operator defines the virtual method GetProlongation
       which enables support for the method FormSystemOperator to define the
       matrix-free global true-dof gradient with imposed boundary conditions. */
   virtual Operator &GetGradient(const Vector &x) const override;

   /// Compute the local (to the MPI rank) energy of the L-vector state @a x.
   real_t GetGridFunctionEnergy(const Vector &x) const override;

   /// Called by NonlinearForm::Update() to reflect changes in the FE space.
   void Update() override;
};

/// 3x3 node-block matrix of the local L-vector, summed from element matrices.
/** Used by EANonlinearFormExtension with NonlinearForm::UseNodeBlockGradient()
    for vector spaces of dimension 3. Block row i and block column j are nodes
    (scalar dofs) of the space; block (i, j) couples the 3 components of node j
    (input) to those of node i (output). Setup() builds the block structure and,
    for every block, the list of element-matrix blocks that add up to it, in
    element order (once per mesh, on the host). Assemble() sums them (once per
    gradient, on the device); each block is summed in that fixed order, without
    atomics, so the result does not depend on the order in which threads run. */
class EANodeBlockMatrix
{
   int nd = 0, ne = 0, ndofs = 0;
   bool byvdim = false, ready = false;
   Array<int> row_ptr;      // ndofs + 1
   Array<int> col;          // block column (node) of each block
   Array<int> diag_slot;    // block (i, i) of each row
   Array<int> transposed;   // slot of block (j, i) for block (i, j)
   Array<int> contrib_ptr;  // number of blocks + 1
   Array<int> contrib_elem; // element of each contribution
   Array<int> contrib_pair; // test node a + nd * trial node b within it
   // Sliced ELL storage: rows in slices of C (C = 32 on GPUs, so that the
   // threads of a warp read consecutive entries; C = 1 on the host, plain
   // CSR). Slice s holds (slice_ptr[s + 1] - slice_ptr[s]) / C block positions
   // per row; position kk of row i (lane l = i % C) is slice_ptr[s] + kk C + l.
   // Entry m = c + 3 d of the block there is
   // vals[9 slice_ptr[s] + (9 kk + m) C + l]. Rows without blocks (nodes of no
   // element) have diag_base -1.
   int C = 1;
   Array<int> slice_ptr;    // number of slices + 1, in block positions
   Array<int> sell_col;     // block column of each position, -1 for padding
   Array<int> sell_tr;      // value base of each position's transposed block
   Array<int> vbase;        // value base (entry 0) of each CSR block slot
   Array<int> diag_base;    // value base of each row's diagonal block
   Vector vals;

public:
   /** @brief Build the structure for the element restriction @a er (gather
       map of @a nelem elements with @a ndof_elem nodes each) of a space with
       @a nodes scalar dofs, 3 components, ordered by vdim if @a by_vdim. */
   /** Returns false (and the matrix stays unusable) if a dof of @a er has a
       negative orientation (not supported). */
   bool Setup(const ElementRestriction &er, int ndof_elem, int nelem, int nodes,
              bool by_vdim);

   /// Whether Setup() succeeded.
   bool Ready() const { return ready; }

   /// Sum the blocks from the element matrices @a ea_data(trial, test, elem).
   void Assemble(const Vector &ea_data);

   /// y = A x, or y = A^T x if @a transpose; @a x and @a y are L-vectors.
   void Mult(const Vector &x, Vector &y, bool transpose) const;

   /// The diagonal of the matrix as an L-vector.
   void GetDiagonal(Vector &diag) const;

   /// Number of nonzero blocks.
   int NumBlocks() const { return col.Size(); }
};

/// Data and methods for element-assembled bilinear forms
class EANonlinearFormExtension : public PANonlinearFormExtension
{
#if defined(MFEM_USE_CUDA)
public:
#else
private:
#endif
   class EAGradient : public Operator
   {
   protected:
      const EANonlinearFormExtension &ext;

   public:
      /// Assumes that @a g is a ldof Vector.
      EAGradient(const EANonlinearFormExtension &ext);

      /// Assumes that @a x and @a y are ldof Vector%s.
      virtual void Mult(const Vector &x, Vector &y) const;

      /// Assumes that @a x and @a y are ldof Vector%s.
      /// Applies the transpose of the element-assembled gradient operator.
      /// This transposes the stored element matrices: y = sum_e R_e^T K_e^T R_e x.
      virtual void MultTranspose(const Vector &x, Vector &y) const;

      /// Assumes that @a g is an ldof Vector.
      void AssembleGrad(const Vector &g);

      /// Apply op(A_e) to every element vector of ext.xe, writing ext.ye.
      void ElementMult(BatchedLinAlg::Op op) const;

      /// Assemble the diagonal of the gradient into the ldof Vector @a diag.
      virtual void AssembleDiagonal(Vector &diag) const;

      /** @brief Define the prolongation Operator for use with methods like
          FormSystemOperator. */
      virtual const Operator *GetProlongation() const
      {
         return ext.fes.GetProlongationMatrix();
      }

      /** @brief Called by PANonlinearFormExtension::Update to reflect changes
          in the FiniteElementSpace. */
      void Update();
   };

#if defined(MFEM_USE_CUDA)
public:
#else
protected:
#endif
   mutable int ne;
   mutable int elemDofs;
   // Element matrices ea_data(trial, test, elem), trial index fastest
   mutable Vector ea_data;
   mutable EAGradient eaGrad;
   // Node-block form of the gradient (NonlinearForm::UseNodeBlockGradient())
   mutable EANodeBlockMatrix node_blocks;
   mutable bool node_blocks_setup = false;
   /// Whether the gradient uses node_blocks (sets them up on first use).
   bool UsesNodeBlocks() const;

public:
   /// Called by NonlinearForm::Update() to reflect changes in the FE space.
   void Update() override;

public:
   EANonlinearFormExtension(const NonlinearForm *nlf,
                            const ElementDofOrdering edf = ElementDofOrdering::LEXICOGRAPHIC);

   using PANonlinearFormExtension::Assemble;
   using PANonlinearFormExtension::Mult;
   using PANonlinearFormExtension::GetGridFunctionEnergy;


   /** @brief Return the gradient as an L-to-L Operator. The input @a x must be
       an L-vector (i.e. GridFunction-size vector). */
   /** Essential boundary conditions are NOT applied to the returned operator.

       The returned gradient Operator defines the virtual method GetProlongation
       which enables support for the method FormSystemOperator to define the
       matrix-free global true-dof gradient with imposed boundary conditions. */
   virtual Operator &GetGradient(const Vector &x) const override;
};

/// Data and methods for fully-assembled bilinear forms
class FANonlinearFormExtension : public EANonlinearFormExtension
{

private:
   class FAGradient : public Operator
   {
   protected:
      const FANonlinearFormExtension &ext;

   public:
      /// Assumes that @a g is a ldof Vector.
      FAGradient(const FANonlinearFormExtension &ext);

      /// Assumes that @a x and @a y are ldof Vector%s.
      virtual void Mult(const Vector &x, Vector &y) const;

      /// Assumes that @a x and @a y are ldof Vector%s.
      /// Delegates to the SparseMatrix MultTranspose.
      virtual void MultTranspose(const Vector &x, Vector &y) const;

      /// Assumes that @a g is an ldof Vector.
      void AssembleGrad(const Vector &g);

      /// Assemble the diagonal of the gradient into the ldof Vector @a diag.
      virtual void AssembleDiagonal(Vector &diag) const;

      /** @brief Define the prolongation Operator for use with methods like
          FormSystemOperator. */
      virtual const Operator *GetProlongation() const
      {
         return ext.fes.GetProlongationMatrix();
      }

      /** @brief Called by PANonlinearFormExtension::Update to reflect changes
          in the FiniteElementSpace. */
      void Update();
   };

protected:
   mutable SparseMatrix *mat = nullptr;
   mutable FAGradient faGrad;

public:
   FANonlinearFormExtension(const NonlinearForm *nlf,
                            const ElementDofOrdering edf = ElementDofOrdering::LEXICOGRAPHIC);

   ~FANonlinearFormExtension() { delete mat; }

   using PANonlinearFormExtension::Assemble;
   using PANonlinearFormExtension::Mult;
   using PANonlinearFormExtension::GetGridFunctionEnergy;

   /** @brief Return the gradient as an L-to-L Operator. The input @a x must be
       an L-vector (i.e. GridFunction-size vector). */
   /** Essential boundary conditions are NOT applied to the returned operator.

       The returned gradient Operator defines the virtual method GetProlongation
       which enables support for the method FormSystemOperator to define the
       matrix-free global true-dof gradient with imposed boundary conditions. */
   virtual Operator &GetGradient(const Vector &x) const override;

   /** @brief Assemble the gradient at the L-vector @a x and return it as a
       local (L-to-L) SparseMatrix, without essential boundary conditions.
       ParNonlinearForm uses it to form the parallel gradient. */
   SparseMatrix &GetGradientMatrix(const Vector &x) const;

};

/// Data and methods for unassembled nonlinear forms
class MFNonlinearFormExtension : public NonlinearFormExtension
{
protected:
   const FiniteElementSpace &fes; // Not owned
   mutable Vector localX, localY;
   const Operator *elem_restrict_lex; // Not owned
   const ElementDofOrdering edf;

public:
   MFNonlinearFormExtension(const NonlinearForm*,
                            const ElementDofOrdering edf_ = ElementDofOrdering::LEXICOGRAPHIC);

   /// Prepare the MFNonlinearFormExtension for evaluation with Mult().
   void Assemble() override;

   /// Perform the action of the MFNonlinearFormExtension.
   /** Both the input, @a x, and output, @a y, vectors are L-vectors, i.e.
       GridFunction-size vectors. */
   void Mult(const Vector &x, Vector &y) const override;

   Operator &GetGradient(const Vector &x) const override
   {
      MFEM_ABORT("TODO");
      return *const_cast<MFNonlinearFormExtension*>(this);
   }

   real_t GetGridFunctionEnergy(const Vector &x) const override
   {
      MFEM_ABORT("TODO");
      return 0.0;
   }

   /// Called by NonlinearForm::Update() to reflect changes in the FE space.
   void Update() override;
};

}
#endif // NONLINEARFORM_EXT_HPP