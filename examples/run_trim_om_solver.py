"""Trim solver using OpenMDAO's BalanceComp + Newton solver.

Finds the angle of attack (alpha) and elevator deflection that simultaneously satisfy:
  - CL = 0.5  (lift condition)
  - Cm = 0.0  (moment balance / trim)
"""


import openmdao.api as om
from optvl import OVLGroup


class TrimFixedPointIteration(om.Group):
    def setup(self):
        # --- Loop for solving CL wrt alpha ---
        # alpha passthrough for fixed-point iteration input
        alpha_passthrough = om.ExecComp("alpha_current = alpha", units="deg")
        self.add_subsystem("alpha_passthrough", alpha_passthrough, promotes_inputs=["alpha"])

        # update alpha via fixed-point iteration (OptCL's CLa is in 1/rad)
        alpha_update = om.ExecComp("alpha = alpha_current + (CL - CL_current) / CLa", alpha={"units": "rad"}, alpha_current={"units": "rad"})
        self.add_subsystem("alpha_update", alpha_update, promotes_inputs=["CL", "CL_current", "CLa"], promotes_outputs=["alpha"])

        self.connect("alpha_passthrough.alpha_current", "alpha_update.alpha_current")

        # --- Loop for solving Cm wrt tail rotation ---
        tail_rotation_passthrough = om.ExecComp("tail_rotation_current = tail_rotation", units="deg")
        self.add_subsystem("tail_rotation_passthrough", tail_rotation_passthrough, promotes_inputs=["tail_rotation"])

        # update tail rotation via fixed-point iteration (OptCL's Cma is in 1/rad)
        tail_rotation_update = om.ExecComp("tail_rotation = tail_rotation_current + (Cm - Cm_current) / dCm_dRotation", tail_rotation={"units": "deg"}, tail_rotation_current={"units": "deg"}, dCm_dRotation={"units": "1/deg"})
        self.add_subsystem("tail_rotation_update", tail_rotation_update, promotes_inputs=["Cm", "Cm_current", "dCm_dRotation"], promotes_outputs=["tail_rotation"])
        self.connect("tail_rotation_passthrough.tail_rotation_current", "tail_rotation_update.tail_rotation_current")
        # set CM derivative here. This is important for convergence!!
        self.set_input_defaults("dCm_dRotation", -0.05832722, units="1/deg")

        


if __name__ == "__main__":

    model = om.Group()
    model.add_subsystem("ovlsolver", OVLGroup(geom_file="../geom_files/aircraft.avl", output_stability_derivs=True))

    # BalanceComp creates two implicit residuals:
    #   alpha    : CL - 0.5 = 0
    #   Elevator : Cm - 0.0 = 0
    # bal = om.BalanceComp()
    # bal.add_balance("alpha",    val=5.0, units="deg", lhs_name="CL", rhs_val=0.5)
    # bal.add_balance("Elevator", val=0.0, units="deg", lhs_name="Cm", rhs_val=0.0)
    # model.add_subsystem("balance", bal)
    model.add_subsystem("trim_solve", TrimFixedPointIteration())

    model.connect("ovlsolver.CL", "trim_solve.CL_current")
    model.connect("ovlsolver.dCL/dalpha", "trim_solve.CLa")
    model.connect("trim_solve.alpha", "ovlsolver.alpha")

    model.connect("ovlsolver.Cm", "trim_solve.Cm_current")
    model.connect("trim_solve.tail_rotation", "ovlsolver.Horizontal Tail:angle")

    # Newton solver closes the feedback loop; ScipyKrylov handles the linear system
    # model.nonlinear_solver = om.NewtonSolver(solve_subsystems=True, iprint=2)
    # model.linear_solver = om.ScipyKrylov(iprint=2)
    # model.linear_solver.precom = om.LinearBlockGS()

    # model.nonlinear_solver.options["atol"] = 1e-10
    # model.nonlinear_solver.options["rtol"] = 1e-10
    # model.nonlinear_solver.options["iprint"] = 2

    model.nonlinear_solver = om.NonlinearBlockGS(iprint=2, maxiter=100, rtol=1e-6, atol=1e-6, use_aitken=True)

    prob = om.Problem(model)
    prob.setup(mode="rev")

    # Initial guesses
    prob.set_val("trim_solve.alpha", 5.0, units="deg")   # deg
    # prob.set_val("balance.Elevator", 0.0)   # deg

    # 

    # target CL and Cm
    prob.set_val("trim_solve.CL", 0.5)
    prob.set_val("trim_solve.Cm", 0.0)

    prob.run_model()

    om.n2(prob, show_browser=False)

    print("\n--- Trim Solution ---")
    print(f"alpha:    {prob.get_val('trim_solve.alpha')[0]:.4f} deg")
    # print(f"Elevator: {prob.get_val('balance.Elevator')[0]:.4f} deg")
    print(f"CL:       {prob.get_val('ovlsolver.CL')[0]:.6f}  (target 0.5)")
    print(f"Cm:       {prob.get_val('ovlsolver.Cm')[0]:.6f}  (target 0.0)")
    print(f"CD:       {prob.get_val('ovlsolver.CD')[0]:.6f}")

    # --- total derivatives ---
    totals = prob.compute_totals(of=["ovlsolver.Cm"], wrt=["ovlsolver.Horizontal Tail:angle"])
    print(totals)
