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

#ifndef MFEM_NONLININTEG
#define MFEM_NONLININTEG

#include "../config/config.hpp"
#include "fe.hpp"
#include "coefficient.hpp"
#include "fespace.hpp"
#include "ceed/interface/operator.hpp"
#include "integrator.hpp"
#include "kernel_dispatch.hpp"

namespace mfem
{

/** @brief This class is used to express the local action of a general nonlinear
    finite element operator. In addition it may provide the capability to
    assemble the local gradient operator and to compute the local energy. */
class NonlinearFormIntegrator : public Integrator
{
public:
   enum Mode
   {
      ELEMENTWISE = 0,       /**< Element-wise integration (default) */
      PATCHWISE = 1,         /**< Patch-wise integration (NURBS meshes) */
      PATCHWISE_REDUCED = 2, /**< Patch-wise integration (NURBS meshes) with
                                  reduced integration rules. */
   };

protected:
   Mode integrationMode = Mode::ELEMENTWISE;

   // CEED extension
   ceed::Operator* ceedOp;

   MemoryType pa_mt = MemoryType::DEFAULT;

   NonlinearFormIntegrator(const IntegrationRule *ir = NULL)
      : Integrator(ir), ceedOp(NULL) { }

public:

   void SetIntegrationMode(Mode m) { integrationMode = m; }


   bool Patchwise() const { return integrationMode != Mode::ELEMENTWISE; }

   /// Set the memory type used for GeometricFactors and other large allocations
   /// in PA extensions.
   void SetPAMemoryType(MemoryType mt) { pa_mt = mt; }


   /// Perform the local action of the NonlinearFormIntegrator
   virtual void AssembleElementVector(const FiniteElement &el,
                                      ElementTransformation &Tr,
                                      const Vector &elfun, Vector &elvect);

   //This function really only be used whenever UMATs are being used,
   //since UMATs require a velocity based solution vector,
   //However, they depend on a lot of variables based on displacements
   //to evolve their models. So, we need to be able to take
   //derivatives using the beginning and the end time step mesh nodes.
   //The other models should be using the one above this
   virtual void AssembleElementVector(const FiniteElement &el,
                                      ElementTransformation &Ttr_beg,
                                      ElementTransformation &Ttr_end,
                                      const Vector &elfun, Vector &elvect, const Vector &elvel);
   /// @brief Perform the local action of the NonlinearFormIntegrator resulting
   /// from a face integral term.
   virtual void AssembleFaceVector(const FiniteElement &el1,
                                   const FiniteElement &el2,
                                   FaceElementTransformations &Tr,
                                   const Vector &elfun, Vector &elvect);

   /// Assemble the local gradient matrix
   virtual void AssembleElementGrad(const FiniteElement &el,
                                    ElementTransformation &Tr,
                                    const Vector &elfun, DenseMatrix &elmat);

   /// @brief Assemble the local action of the gradient of the
   /// NonlinearFormIntegrator resulting from a face integral term.
   virtual void AssembleFaceGrad(const FiniteElement &el1,
                                 const FiniteElement &el2,
                                 FaceElementTransformations &Tr,
                                 const Vector &elfun, DenseMatrix &elmat);

   /// Compute the local energy
   virtual real_t GetElementEnergy(const FiniteElement &el,
                                   ElementTransformation &Tr,
                                   const Vector &elfun);

   /// Method defining partial assembly.
   /** The result of the partial assembly is stored internally so that it can be
       used later in the methods AddMultPA(). */
   virtual void AssemblePA(const FiniteElementSpace &fes);

   /** The result of the partial assembly is stored internally so that it can be
       used later in the methods AddMultPA().
       Used with BilinearFormIntegrators that have different spaces. */
   virtual void AssemblePA(const FiniteElementSpace &trial_fes,
                           const FiniteElementSpace &test_fes);

   /** @brief Prepare the integrator for partial assembly (PA) gradient
       evaluations on the given FE space @a fes at the state @a x. */
   /** The result of the partial assembly is stored internally so that it can be
       used later in the methods AddMultGradPA() and AssembleGradDiagonalPA().
       The state Vector @a x is an E-vector. */
   virtual void AssembleGradPA(const Vector &x, const FiniteElementSpace &fes);

   /** @brief Prepare the integrator for element assembly (EA) gradient
       evaluations on the given FE space @a fes at the state @a x. */
   /** The result of the element assembly is stored internally so that it can be
       used later in the methods AddMultGradPA() and AssembleGradDiagonalEA().
       The state Vector @a x is an E-vector.
       The resulting element matrix data is stored in EA data*/
   virtual void AssembleGradEA(const Vector &x, const FiniteElementSpace &fes,
                               Vector &ea_data);

   /// Compute the local (to the MPI rank) energy with partial assembly.
   /** Here the state @a x is an E-vector. This method can be called only after
       the method AssemblePA() has been called. */
   virtual real_t GetLocalStateEnergyPA(const Vector &x) const;

   /// Method for partially assembled action.
   /** Perform the action of integrator on the input @a x and add the result to
       the output @a y. Both @a x and @a y are E-vectors, i.e. they represent
       the element-wise discontinuous version of the FE space.

       This method can be called only after the method AssemblePA() has been
       called. */
   virtual void AddMultPA(const Vector &x, Vector &y) const;

   /** @brief Prepare the integrator for partial assembly (PA) gradient
       evaluations on the given FE space @a fes */
   /** The result of the partial assembly is stored internally so that it can be
       used later in the methods AddMultGradPA() and AssembleGradDiagonalPA().
       The state Vector @a x is an E-vector. */
   virtual void AssembleGradPA(const FiniteElementSpace &fes);
   /// Method for partially assembled transposed action of the gradient.
   /** Perform the action of operator y += K^T x where K is the gradient
       (Jacobian) of the operator F at the linearization point set in
       AssembleGradPA. The vectors @a x and @a y are E-vectors.

       For symmetric tangent stiffness matrices, this is identical to
       AddMultGradPA. For non-symmetric tangents (e.g., crystal plasticity
       with non-associated flow), the transpose action differs from the
       forward action. Subclasses must override this when the tangent is
       potentially non-symmetric.

       The default implementation aborts to flag missing overrides early.
   */
   virtual void AddMultTransposeGradPA(const Vector &x, Vector &y) const
   {
      MFEM_ABORT("AddMultTransposeGradPA not implemented for this integrator.");
   }
   /// Method defining element assembly.
   /** The result of the element assembly is added to the @a emat Vector if
       @a add is true. Otherwise, if @a add is false, we set @a emat. This is
       the signature of BilinearFormIntegrator::AssembleEA(), which overrides
       it. */
   virtual void AssembleEA(const FiniteElementSpace &fes, Vector &emat,
                           const bool add = true);

   /// Method for partially assembled gradient action.
   /** All arguments are E-vectors. This method can be called only after the
       method AssembleGradPA() has been called.

       @param[in]     x  The gradient Operator is applied to the Vector @a x.
       @param[in,out] y  The result Vector: $ y += G x $. */
   virtual void AddMultGradPA(const Vector &x, Vector &y) const;

   /** @brief Optional partially assembled gradient action through an element
       restriction: $ y = R^T G_e R x $, or $ y = R^T G_e^T R x $ when
       @a transpose is true. */
   /** PANonlinearFormExtension calls this method, when the form has this
       domain integrator only, instead of applying R, AddMultGradPA() (or
       AddMultTransposeGradPA()) and R^T separately, so that an implementation
       can fuse the restriction into its element kernel and skip the
       E-vectors. To give the same result as that path, an implementation must
       add the element contributions to each entry of @a y in element order,
       as ElementRestriction::MultTranspose() does. This method can be called
       only after the method AssembleGradPA() has been called.

       @param[in]  er         The element restriction R of the FE space.
       @param[in]  x          The input L-vector.
       @param[out] ye         An E-vector the method may use as work space.
       @param[out] y          The result L-vector, overwritten.
       @param[in]  transpose  Apply $ G_e^T $ instead of $ G_e $.
       @return false, without doing anything, if the integrator does not
       implement this method (the default); PANonlinearFormExtension then
       uses the separate restriction and element steps. */
   virtual bool MultGradPARestricted(const ElementRestriction &/*er*/,
                                     const Vector &/*x*/, Vector &/*ye*/,
                                     Vector &/*y*/, bool /*transpose*/) const
   { return false; }

   /// Method for computing the diagonal of the gradient with partial assembly.
   /** The result Vector @a diag is an E-Vector. This method can be called only
       after the method AssembleGradPA() has been called.

       @param[in,out] diag  The result Vector: $ diag += diag(G) $. */
   virtual void AssembleGradDiagonalPA(Vector &diag) const;

   /// Indicates whether this integrator can use a Ceed backend.
   virtual bool SupportsCeed() const { return false; }

   /// Method defining fully unassembled operator.
   virtual void AssembleMF(const FiniteElementSpace &fes);

   /** Perform the action of integrator on the input @a x and add the result to
       the output @a y. Both @a x and @a y are E-vectors, i.e. they represent
       the element-wise discontinuous version of the FE space.

       This method can be called only after the method AssembleMF() has been
       called. */
   virtual void AddMultMF(const Vector &x, Vector &y) const;

   ceed::Operator& GetCeedOp() { return *ceedOp; }

   virtual ~NonlinearFormIntegrator()
   {
      delete ceedOp;
   }
};

/** The abstract base class BlockNonlinearFormIntegrator is
    a generalization of the NonlinearFormIntegrator class suitable
    for block state vectors. */
class BlockNonlinearFormIntegrator
{
public:
   /// Compute the local energy
   virtual real_t GetElementEnergy(const Array<const FiniteElement *>&el,
                                   ElementTransformation &Tr,
                                   const Array<const Vector *>&elfun);

   /// Perform the local action of the BlockNonlinearFormIntegrator
   virtual void AssembleElementVector(const Array<const FiniteElement *> &el,
                                      ElementTransformation &Tr,
                                      const Array<const Vector *> &elfun,
                                      const Array<Vector *> &elvec);

   virtual void AssembleFaceVector(const Array<const FiniteElement *> &el1,
                                   const Array<const FiniteElement *> &el2,
                                   FaceElementTransformations &Tr,
                                   const Array<const Vector *> &elfun,
                                   const Array<Vector *> &elvect);

   /// Assemble the local gradient matrix
   virtual void AssembleElementGrad(const Array<const FiniteElement*> &el,
                                    ElementTransformation &Tr,
                                    const Array<const Vector *> &elfun,
                                    const Array2D<DenseMatrix *> &elmats);

   virtual void AssembleFaceGrad(const Array<const FiniteElement *>&el1,
                                 const Array<const FiniteElement *>&el2,
                                 FaceElementTransformations &Tr,
                                 const Array<const Vector *> &elfun,
                                 const Array2D<DenseMatrix *> &elmats);

   virtual ~BlockNonlinearFormIntegrator() { }
};

/// Abstract class for nonlinear models
class NonlinearModel
{
protected:
   ElementTransformation *Ttr; /**< Reference-element to target-element
                                    transformation. */

public:
   NonlinearModel() : Ttr(NULL) { }
   virtual ~NonlinearModel() { }

   /// A reference-element to target-element transformation that can be used to
   /// evaluate Coefficient%s.
   /** @note It is assumed that Ttr_.SetIntPoint() is already called for the
       point of interest. */
   void SetTransformation(ElementTransformation &Ttr_) { Ttr = &Ttr_; }

   /** @brief Evaluate the strain energy density function, W = W(Jpt).
       @param[in] Jpt  Represents the target->physical transformation
                       Jacobian matrix. */
   virtual real_t EvalW(const DenseMatrix &Jpt) const = 0;

   /** @brief Evaluate the 1st Piola-Kirchhoff stress tensor, P = P(Jpt).
       @param[in] Jpt  Represents the target->physical transformation
                       Jacobian matrix.
       @param[out]  P  The evaluated 1st Piola-Kirchhoff stress tensor. */
   virtual void EvalP(const DenseMatrix &Jpt, DenseMatrix &P) const = 0;

   /** @brief Evaluate the derivative of the 1st Piola-Kirchhoff stress tensor
       and assemble its contribution to the local gradient matrix 'A'.
       @param[in] Jpt     Represents the target->physical transformation
                          Jacobian matrix.
       @param[in] DS      Gradient of the basis matrix (dof x dim).
       @param[in] weight  Quadrature weight coefficient for the point.
       @param[in,out]  A  Local gradient matrix where the contribution from this
                          point will be added.

       Computes weight * d(dW_dxi)_d(xj) at the current point, for all i and j,
       where x1 ... xn are the FE dofs. This function is usually defined using
       the matrix invariants and their derivatives.
   */
   virtual void AssembleH(const DenseMatrix &Jpt, const DenseMatrix &DS,
                          const real_t weight, DenseMatrix &A) const = 0;
};


/// Abstract class for hyperelastic models
class HyperelasticModel : public NonlinearModel
{
public:

   /** @brief Evaluate the strain energy density function, W = W(Jpt).
       @param[in] Jpt  Represents the target->physical transformation
                       Jacobian matrix. */
   virtual double EvalW(const DenseMatrix &Jpt) const = 0;

};

/** Inverse-harmonic hyperelastic model with a strain energy density function
    given by the formula: W(J) = (1/2) det(J) Tr((J J^t)^{-1}) where J is the
    deformation gradient. */
class InverseHarmonicModel : public HyperelasticModel
{
protected:
   mutable DenseMatrix Z, S; // dim x dim
   mutable DenseMatrix G, C; // dof x dim

public:
   real_t EvalW(const DenseMatrix &J) const override;

   void EvalP(const DenseMatrix &J, DenseMatrix &P) const override;

   void AssembleH(const DenseMatrix &J, const DenseMatrix &DS,
                  const real_t weight, DenseMatrix &A) const override;
};


/** Neo-Hookean hyperelastic model with a strain energy density function given
    by the formula: $(\mu/2)(\bar{I}_1 - dim) + (K/2)(det(J)/g - 1)^2$ where
    J is the deformation gradient and $$\bar{I}_1 = (det(J))^{-2/dim} Tr(J
    J^t)$$. The parameters $\mu$ and K are the shear and bulk moduli,
    respectively, and g is a reference volumetric scaling. */
class NeoHookeanModel : public HyperelasticModel
{
protected:
   mutable real_t mu, K, g;
   Coefficient *c_mu, *c_K, *c_g;
   bool have_coeffs;

   mutable DenseMatrix Z;    // dim x dim
   mutable DenseMatrix G, C; // dof x dim

   inline void EvalCoeffs() const;

public:
   NeoHookeanModel(real_t mu_, real_t K_, real_t g_ = 1.0)
      : mu(mu_), K(K_), g(g_), have_coeffs(false) { c_mu = c_K = c_g = NULL; }

   NeoHookeanModel(Coefficient &mu_, Coefficient &K_, Coefficient *g_ = NULL)
      : mu(0.0), K(0.0), g(1.0), c_mu(&mu_), c_K(&K_), c_g(g_),
        have_coeffs(true) { }

   real_t EvalW(const DenseMatrix &J) const override;

   void EvalP(const DenseMatrix &J, DenseMatrix &P) const override;

   void AssembleH(const DenseMatrix &J, const DenseMatrix &DS,
                  const real_t weight, DenseMatrix &A) const override;
};


/** Hyperelastic integrator for any given HyperelasticModel.

    Represents $ \int W(Jpt) dx $ over a target zone, where W is the
    @a model's strain energy density function, and Jpt is the Jacobian of the
    target->physical coordinates transformation. The target configuration is
    given by the current mesh at the time of the evaluation of the integrator.
*/
class HyperelasticNLFIntegrator : public NonlinearFormIntegrator
{
private:
   HyperelasticModel *model;

   //   Jrt: the Jacobian of the target-to-reference-element transformation.
   //   Jpr: the Jacobian of the reference-to-physical-element transformation.
   //   Jpt: the Jacobian of the target-to-physical-element transformation.
   //     P: represents dW_d(Jtp) (dim x dim).
   //   DSh: gradients of reference shape functions (dof x dim).
   //    DS: gradients of the shape functions in the target (stress-free)
   //        configuration (dof x dim).
   // PMatI: coordinates of the deformed configuration (dof x dim).
   // PMatO: reshaped view into the local element contribution to the operator
   //        output - the result of AssembleElementVector() (dof x dim).
   DenseMatrix DSh, DS, Jrt, Jpr, Jpt, P, PMatI, PMatO;

public:
   /** @param[in] m  HyperelasticModel that will be integrated. */
   HyperelasticNLFIntegrator(HyperelasticModel *m) : model(m) { }

   /** @brief Computes the integral of W(Jacobian(Trt)) over a target zone
       @param[in] el     Type of FiniteElement.
       @param[in] Ttr    Represents ref->target coordinates transformation.
       @param[in] elfun  Physical coordinates of the zone. */
   real_t GetElementEnergy(const FiniteElement &el,
                           ElementTransformation &Ttr,
                           const Vector &elfun) override;

   using NonlinearFormIntegrator::AssembleElementVector;
   void AssembleElementVector(const FiniteElement &el,
                              ElementTransformation &Ttr,
                              const Vector &elfun, Vector &elvect) override;

   void AssembleElementGrad(const FiniteElement &el,
                            ElementTransformation &Ttr,
                            const Vector &elfun, DenseMatrix &elmat) override;
protected:
   const IntegrationRule* GetDefaultIntegrationRule(
      const FiniteElement& trial_fe,
      const FiniteElement& test_fe,
      const ElementTransformation& trans) const override;
};

/** Hyperelastic incompressible Neo-Hookean integrator with the PK1 stress
    $P = \mu F - p F^{-T}$ where $\mu$ is the shear modulus,
    $p$ is the pressure, and $F$ is the deformation gradient */
class IncompressibleNeoHookeanIntegrator : public BlockNonlinearFormIntegrator
{
private:
   Coefficient *c_mu;
   DenseMatrix DSh_u, DS_u, J0i, J, J1, Finv, P, F, FinvT;
   DenseMatrix PMatI_u, PMatO_u, PMatI_p, PMatO_p, Z, G, C;
   Vector Sh_p;

public:
   IncompressibleNeoHookeanIntegrator(Coefficient &mu_) : c_mu(&mu_) { }

   real_t GetElementEnergy(const Array<const FiniteElement *>&el,
                           ElementTransformation &Tr,
                           const Array<const Vector *> &elfun) override;

   /// Perform the local action of the NonlinearFormIntegrator
   void AssembleElementVector(const Array<const FiniteElement *> &el,
                              ElementTransformation &Tr,
                              const Array<const Vector *> &elfun,
                              const Array<Vector *> &elvec) override;

   /// Assemble the local gradient matrix
   void AssembleElementGrad(const Array<const FiniteElement*> &el,
                            ElementTransformation &Tr,
                            const Array<const Vector *> &elfun,
                            const Array2D<DenseMatrix *> &elmats) override;
};


class VectorConvectionNLFIntegrator : public NonlinearFormIntegrator
{
private:
   Coefficient *Q{};
   DenseMatrix dshape, dshapex, EF, gradEF, ELV, elmat_comp;
   Vector shape;
   // PA extension
   int dim, ne, nq, d1d, q1d;
   Vector pa_adj, pa_u;
   const DofToQuad *maps;         ///< Not owned
   const GeometricFactors *geom;  ///< Not owned

public:
   struct Kernels { Kernels(); };

   VectorConvectionNLFIntegrator(Coefficient &q): Q(&q) { static Kernels kernels; }

   VectorConvectionNLFIntegrator() { static Kernels kernels; }

   static const IntegrationRule &GetRule(const FiniteElement &fe,
                                         const ElementTransformation &T);

   using NonlinearFormIntegrator::AssembleElementVector;
   void AssembleElementVector(const FiniteElement &el,
                              ElementTransformation &trans,
                              const Vector &elfun,
                              Vector &elvect) override;

   void AssembleElementGrad(const FiniteElement &el,
                            ElementTransformation &trans,
                            const Vector &elfun,
                            DenseMatrix &elmat) override;

   using NonlinearFormIntegrator::AssemblePA;

   void AssemblePA(const FiniteElementSpace &fes) override;

   using NonlinearFormIntegrator::AssembleGradPA;
   void AssembleGradPA(const Vector &x, const FiniteElementSpace &fes) override;

   void AddMultPA(const Vector &x, Vector &y) const override;

   using AddMultPAType =
      void(*)(const int ne, const real_t *B, const real_t *G, const real_t *A,
              const real_t *x, real_t *y,
              const int d1d, const int q1d);
   MFEM_REGISTER_KERNELS(AddMultPAKernels, AddMultPAType, (int, int, int));

   void AddMultGradPA(const Vector &x, Vector &y) const override;

   using AddMultGradPAType =
      void(*)(const int ne, const real_t *B, const real_t *G, const real_t *A,
              const real_t *u, const real_t *x, real_t *y,
              const int d1d, const int q1d);

   MFEM_REGISTER_KERNELS(AddMultGradPA2D, AddMultGradPAType, (int, int));
   MFEM_REGISTER_KERNELS(AddMultGradPA3D, AddMultGradPAType, (int, int));

   void AssembleGradDiagonalPA(Vector &) const override;

   using GradDiagPAType =
      void (*)(const int ne, const real_t *B, const real_t *G, const real_t *A,
               const real_t *u, real_t *y,
               const int d1d, const int q1d);

   MFEM_REGISTER_KERNELS(GradDiagPA2D, GradDiagPAType, (int, int));
   MFEM_REGISTER_KERNELS(GradDiagPA3D, GradDiagPAType, (int, int));

   template <int DIM, int D1D, int Q1D>
   static void AddSpecialization()
   {
      AddMultPAKernels::Specialization<DIM, D1D, Q1D>::Add();
      if constexpr (DIM == 2)
      {
         AddMultGradPA2D::Specialization<D1D, Q1D>::Add();
         GradDiagPA2D::Specialization<D1D, Q1D>::Add();
      }
      else if constexpr (DIM == 3)
      {
         AddMultGradPA3D::Specialization<D1D, Q1D>::Add();
         GradDiagPA3D::Specialization<D1D, Q1D>::Add();
      }
   }

   void AssembleMF(const FiniteElementSpace &fes) override;

   void AddMultMF(const Vector &x, Vector &y) const override;

protected:
   const IntegrationRule* GetDefaultIntegrationRule(
      const FiniteElement& trial_fe,
      const FiniteElement& test_fe,
      const ElementTransformation& trans) const override
   {
      return &GetRule(test_fe, trans);
   }
};


/** This class is used to assemble the convective form of the nonlinear term
    arising in the Navier-Stokes equations $(u \cdot \nabla v, w )$.
    Partial assembly is not supported; use VectorConvectionNLFIntegrator. */
class ConvectiveVectorConvectionNLFIntegrator :
   public VectorConvectionNLFIntegrator
{
private:
   Coefficient *Q{};
   DenseMatrix dshape, dshapex, EF, gradEF, ELV, elmat_comp;
   Vector shape;

public:
   ConvectiveVectorConvectionNLFIntegrator(Coefficient &q): Q(&q) { }

   ConvectiveVectorConvectionNLFIntegrator() = default;

   void AssembleElementGrad(const FiniteElement &el,
                            ElementTransformation &trans,
                            const Vector &elfun,
                            DenseMatrix &elmat) override;

   using NonlinearFormIntegrator::AssemblePA;
   void AssemblePA(const FiniteElementSpace &fes) override;
   using NonlinearFormIntegrator::AssembleGradPA;
   void AssembleGradPA(const Vector &x, const FiniteElementSpace &fes) override;
   void AddMultPA(const Vector &x, Vector &y) const override;
   void AddMultGradPA(const Vector &x, Vector &y) const override;
   void AssembleGradDiagonalPA(Vector &diag) const override;
};


/** This class is used to assemble the skew-symmetric form of the nonlinear term
    arising in the Navier-Stokes equations
    $.5*(u \cdot \nabla v, w ) - .5*(u \cdot \nabla w, v )$.
    Partial assembly is not supported; use VectorConvectionNLFIntegrator. */
class SkewSymmetricVectorConvectionNLFIntegrator :
   public VectorConvectionNLFIntegrator
{
private:
   Coefficient *Q{};
   DenseMatrix dshape, dshapex, EF, gradEF, ELV, elmat_comp;
   Vector shape;

public:
   SkewSymmetricVectorConvectionNLFIntegrator(Coefficient &q): Q(&q) { }

   SkewSymmetricVectorConvectionNLFIntegrator() = default;

   void AssembleElementGrad(const FiniteElement &el,
                            ElementTransformation &trans,
                            const Vector &elfun,
                            DenseMatrix &elmat) override;

   using NonlinearFormIntegrator::AssemblePA;
   void AssemblePA(const FiniteElementSpace &fes) override;
   using NonlinearFormIntegrator::AssembleGradPA;
   void AssembleGradPA(const Vector &x, const FiniteElementSpace &fes) override;
   void AddMultPA(const Vector &x, Vector &y) const override;
   void AddMultGradPA(const Vector &x, Vector &y) const override;
   void AssembleGradDiagonalPA(Vector &diag) const override;
};

}

#endif
