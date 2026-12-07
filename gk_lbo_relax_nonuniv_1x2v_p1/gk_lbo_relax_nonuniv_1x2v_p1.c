#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_const.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_util.h>
#include <gkyl_spitzer_coll_freq.h>

#include <rt_arg_parse.h>

struct lbo_relax_ctx
{ 
  int cdim, vdim; // Dimensionality.

  double epsilon0; // Permittivity of free space.
  double mass_elc; // Electron mass.
  double mass_ion; // Ion mass.
  double charge_elc; // Electron charge.
  double charge_ion; // Ion charge.

  double n0; // Reference number density (1 / m^3).
  double Te; // Electron temperature.
  double Ti; // Electron temperature.
  double B0; // Reference magnetic field strength (Tesla).

  double upar_elc; // Parallel electron drift speed.
  double T_par_elc; // Parallel electron temperature.
  double T_perp_elc; // Perpendicular electron temperature.
  double upar_ion; // Parallel ion drift speed.
  double T_par_ion; // Parallel ion temperature.
  double T_perp_ion; // Perpendicular ion temperature.

  double nu_elc; // Electron collision frequency.
  double nu_ion; // Ion collision frequency.

  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.

  int Nz; // Number of cells along the magnetic field.
  int Nvpar; // Number of cells in v_parallel.
  int Nmu; // Number of cells in mu.
  int poly_order; // Polynomial order.
  int cells[GKYL_MAX_DIM]; // Number of cells in each direction.

  double Lz; // Domain size along the field.

  // Physical velocity space limits
  double vpar_max_elc; // Parallel velocity extents for electrons.
  double mu_max_elc; // Maximum magnetic moment for electrons.
  double vpar_max_ion; // Parallel velocity extents for ions.
  double mu_max_ion; // Maximum magnetic moment for ions.

  // Computational velocity space limits
  double vpar_min_elc_c, vpar_max_elc_c;
  double mu_min_elc_c, mu_max_elc_c;
  double vpar_min_ion_c, vpar_max_ion_c;
  double mu_min_ion_c, mu_max_ion_c;

  double cfl_frac; // CFL coefficient.

  int frames_per_decade;
  double t_end; // End time.
  int num_frames; // Number of output frames.
  double write_phase_freq; // Frequency of writing phase-space diagnostics (as a fraction of num_frames).
  int int_diag_calc_num; // Number of integrated diagnostics computations (=INT_MAX for every step).
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

double coulombLog_sr(double qs, double qr, double ms, double mr, double ns, double nr, double vts, double vtr, double B0)
{
  // Coulomb logarithm in Gkeyll (see online documentation):
  double eps0 = GKYL_EPSILON0; // Permittivity of free space.
  double hbar = GKYL_PLANCKS_CONSTANT_H/(2.*M_PI);
  double m_sr = ms*mr/(ms+mr);
  double u_sr = sqrt(3.*pow(vts,2)+3.*pow(vtr,2));
  double omega_ps = sqrt(ns*pow(qs,2)/(ms*eps0));
  double omega_pr = sqrt(nr*pow(qr,2)/(mr*eps0));
  double omega_cs = fabs(qs*B0/ms);
  double omega_cr = fabs(qr*B0/mr);
  double rMax = 1./sqrt( (pow(omega_ps,2)+pow(omega_cs,2))/(pow(vts,2)+3.*pow(vts,2))
                        +(pow(omega_pr,2)+pow(omega_cr,2))/(pow(vtr,2)+3.*pow(vts,2)) );
  double rMin = fmax(fabs(qs*qr)/(4.*M_PI*eps0*m_sr*pow(u_sr,2)), hbar/(2.*exp(0.5)*u_sr*m_sr));
  return 0.5*log(1. + pow(rMax/rMin,2));
}

double nu_ss(double qs, double ms, double ns, double us, double vts, double B0)
{
  // Like-species collision frequency.
  double eps0 = GKYL_EPSILON0; // Permittivity of free space.
  double logLambda = coulombLog_sr(qs, qs, ms, ms, ns, ns, vts, vts, B0);
  return (1./sqrt(2.0))*pow(qs,4)*ns*logLambda/(3.0*(pow(2.0*M_PI,3.0/2.0))*pow(eps0,2)*pow(ms,2)*(pow(vts,3.0)));
}

double nu_sr(double qs, double qr, double ms, double mr, double ns, double nr, double vts, double vtr, double B0)
{
  // Cross-species collision frequency.
  double eps0 = GKYL_EPSILON0;
  double hbar = GKYL_PLANCKS_CONSTANT_H/2/M_PI;
  double eV   = GKYL_ELEMENTARY_CHARGE;
  double alpha_E = gkyl_calc_Morse_alpha_E(ns, nr, ms, mr, qs, qr, pow(vts,2)*ms, pow(vtr,2)*mr, B0, eps0, hbar, eV);
  double delta_sr = 1.0;
  double beta = 0.0;
  return alpha_E*(ms+mr)/(delta_sr*(1.0+beta)*ms*ns);
}

struct lbo_relax_ctx
create_ctx(void)
{
  int cdim = 1, vdim = 2; // Dimensionality.

  // Physical constants (using non-normalized physical units).
  double epsilon0 = GKYL_EPSILON0; // Permittivity of free space.
  double eV = GKYL_ELEMENTARY_CHARGE; // Proton charge.
  double mass_elc = GKYL_ELECTRON_MASS; // Electron mass.
  double mass_ion = 2.014*GKYL_PROTON_MASS; // Ion mass.
  double charge_elc = -eV; // Electron charge.
  double charge_ion = eV; // Ion charge.

  double n0 = 7.0e19; //  Reference number density (1 / m^3).
  double Te = 300.0*eV; // Electron temperature.
  double Ti = 200.0*eV; // Ion temperature.
  double B0 = 1.0; // Magnetic field axis (simple toroidal coordinates).

  double alpha = 1.3;
  double T_par_elc = Te; // Parallel electron temperature.
  double T_perp_elc = alpha*Te; // Perpendicular electron temperature.
  double T_par_ion = Ti; // Parallel ion temperature.
  double T_perp_ion = alpha*Ti; // Perpendicular ion temperature.

  Te = (T_par_elc + 2.0*T_perp_elc)/3.0;
  Ti = (T_par_ion + 2.0*T_perp_ion)/3.0;

  double vte = sqrt(Te / mass_elc); // Electron thermal velocity.
  double vti = sqrt(Ti / mass_ion); // Electron thermal velocity.

  // Bulk flow speed along B-field in terms of reference temperatures.
  double upar_elc = 0.5*sqrt(mass_elc/mass_ion)*vte;
  double upar_ion = 50.0*(mass_elc/mass_ion)*vti;

  // Coulomb logarithm and collision frequency.
  double nu_elc = nu_ss(charge_elc, mass_elc, n0, upar_elc, vte, B0);
  double nu_ion = nu_ss(charge_ion, mass_ion, n0, upar_ion, vti, B0);
  printf("nu_elc = %g\n",nu_elc);
  printf("nu_ion = %g\n",nu_ion);

  double nu_elc_ion = nu_sr(charge_elc, charge_ion, mass_elc, mass_ion, n0, n0, vte, vti, B0);
  double nu_ion_elc = nu_sr(charge_ion, charge_elc, mass_ion, mass_elc, n0, n0, vti, vte, B0);
  printf("nu_elc_ion = %g\n",nu_elc_ion);
  printf("nu_ion_elc = %g\n",nu_ion_elc);
  
  int Nz = 1; // Number of cells in z, originally 8.
  int Nvpar = 12; // Number of cells in vpar.
  int Nmu = 16; // Number of cells in mu.

  // Physical velocity space limits.
  double vpar_max_elc =  5.0*vte;
  double mu_max_elc = mass_elc*pow(5.0*vte,2)/(2.0*B0);
  double vpar_max_ion =  5.0*vti;
  double mu_max_ion = mass_ion*pow(5.0*vti,2)/(2.0*B0);

  // Computational velocity space limits.
  double vpar_min_elc_c = -vpar_max_elc;
  double vpar_max_elc_c = vpar_max_elc;
  double mu_min_elc_c = 0.;
  double mu_max_elc_c = mu_max_elc;
  double vpar_min_ion_c = -vpar_max_ion;
  double vpar_max_ion_c = vpar_max_ion;
  double mu_min_ion_c = 0.;
  double mu_max_ion_c = mu_max_ion;

  double Lz = 4.0; // Domain size along the field.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  int frames_per_decade = 30;
  double t_end_frac = 0.01;
  double num_frames = frames_per_decade;

  double t_end = t_end_frac/nu_ion;
  double write_phase_freq = 0.2; // Frequency of writing phase-space diagnostics (as a fraction of num_frames).
  int int_diag_calc_num = num_frames*100;
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct lbo_relax_ctx ctx = {
    .cdim = cdim,
    .vdim = vdim,
    .epsilon0 = epsilon0,
    .mass_elc = mass_elc,
    .mass_ion = mass_ion,
    .charge_elc = charge_elc,
    .charge_ion = charge_ion,
    .n0 = n0,
    .Te = Te,
    .Ti = Ti,
    .B0 = B0,
    .upar_elc = upar_elc,
    .T_par_elc = T_par_elc,
    .T_perp_elc = T_perp_elc,
    .upar_ion = upar_ion,
    .T_par_ion = T_par_ion,
    .T_perp_ion = T_perp_ion,
    .nu_elc = nu_elc,
    .nu_ion = nu_ion,
    .vte = vte,
    .vti = vti,
    .Nz = Nz,
    .Nvpar = Nvpar,
    .Nmu = Nmu,
    .cells = {Nz, Nvpar, Nmu},
    .Lz = Lz,
    // Physical velocity space limits
    .vpar_max_elc = vpar_max_elc,
    .mu_max_elc = mu_max_elc,
    .vpar_max_ion = vpar_max_ion,
    .mu_max_ion = mu_max_ion,
    // Computational velocity space limits
    .vpar_min_elc_c = vpar_min_elc_c,
    .vpar_max_elc_c = vpar_max_elc_c,
    .mu_min_elc_c = mu_min_elc_c,
    .mu_max_elc_c = mu_max_elc_c,
    .vpar_min_ion_c = vpar_min_ion_c,
    .vpar_max_ion_c = vpar_max_ion_c,
    .mu_min_ion_c = mu_min_ion_c,
    .mu_max_ion_c = mu_max_ion_c,
    .poly_order = poly_order,
    .cfl_frac = cfl_frac,
    .frames_per_decade = frames_per_decade,
    .t_end = t_end, 
    .num_frames = num_frames, 
    .write_phase_freq = write_phase_freq,
    .int_diag_calc_num = int_diag_calc_num,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  return ctx;
}

void
init_density_elc(double t, const double* GKYL_RESTRICT xn, double* GKYL_RESTRICT fout, void* ctx)
{
  struct lbo_relax_ctx *app = ctx;

  double n0 = app->n0;

  // Set electron total number density.
  fout[0] = n0;
}

void
init_upar_elc(double t, const double* GKYL_RESTRICT xn, double* GKYL_RESTRICT fout, void* ctx)
{
  struct lbo_relax_ctx *app = ctx;

  double upar_elc = app->upar_elc;
  // Set electron parallel velocity.
  fout[0] = upar_elc;
}

void
init_Tpar_elc(double t, const double* GKYL_RESTRICT xn, double* GKYL_RESTRICT fout, void* ctx)
{
  struct lbo_relax_ctx *app = ctx;

  double T_par_elc = app->T_par_elc;

  // Set electron parallel temperature.
  fout[0] = T_par_elc;
}

void
init_Tperp_elc(double t, const double* GKYL_RESTRICT xn, double* GKYL_RESTRICT fout, void* ctx)
{
  struct lbo_relax_ctx *app = ctx;

  double T_perp_elc = app->T_perp_elc;

  // Set electron perpendicular temperature.
  fout[0] = T_perp_elc;
}

void
init_density_ion(double t, const double* GKYL_RESTRICT xn, double* GKYL_RESTRICT fout, void* ctx)
{
  struct lbo_relax_ctx *app = ctx;

  double n0 = app->n0;

  // Set ion total number density.
  fout[0] = n0;
}

void
init_upar_ion(double t, const double* GKYL_RESTRICT xn, double* GKYL_RESTRICT fout, void* ctx)
{
  struct lbo_relax_ctx *app = ctx;

  double upar_ion = app->upar_ion;
  // Set ion parallel velocity.
  fout[0] = upar_ion;
}

void
init_Tpar_ion(double t, const double* GKYL_RESTRICT xn, double* GKYL_RESTRICT fout, void* ctx)
{
  struct lbo_relax_ctx *app = ctx;

  double T_par_ion = app->T_par_ion;

  // Set ion parallel temperature.
  fout[0] = T_par_ion;
}

void
init_Tperp_ion(double t, const double* GKYL_RESTRICT xn, double* GKYL_RESTRICT fout, void* ctx)
{
  struct lbo_relax_ctx *app = ctx;

  double T_perp_ion = app->T_perp_ion;

  // Set ion perpendicular temperature.
  fout[0] = T_perp_ion;
}

static inline void
mapc2p(double t, const double* GKYL_RESTRICT zc, double* GKYL_RESTRICT xp, void* ctx)
{
  // Set physical coordinates (X, Y, Z) from computational coordinates (x, y, z).
  xp[0] = zc[0]; xp[1] = zc[1]; xp[2] = zc[2];
}

void
bfield_func(double t, const double* GKYL_RESTRICT zc, double* GKYL_RESTRICT fout, void* ctx)
{
  struct lbo_relax_ctx *app = ctx;

  double B0 = app->B0;

  // Set magnetic field.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = B0;
}

void
calc_integrated_diagnostics(struct gkyl_tm_trigger* iot, gkyl_gyrokinetic_app* app, double t_curr, bool force_calc)
{
  if (gkyl_tm_trigger_check_and_bump(iot, t_curr) || force_calc) {
    gkyl_gyrokinetic_app_calc_integrated_mom(app, t_curr);
  }
}

void
write_data(struct gkyl_tm_trigger* iot_conf, struct gkyl_tm_trigger* iot_phase,
  gkyl_gyrokinetic_app* app, double t_curr, bool force_write)
{
  bool trig_now_conf = gkyl_tm_trigger_check_and_bump(iot_conf, t_curr);
  if (trig_now_conf || force_write) {
    int frame = (!trig_now_conf) && force_write? iot_conf->curr : iot_conf->curr-1;
    gkyl_gyrokinetic_app_write_conf(app, t_curr, frame);
    gkyl_gyrokinetic_app_write_integrated_mom(app);
    gkyl_gyrokinetic_app_write_sundials_diagnostics(app);
  }

  bool trig_now_phase = gkyl_tm_trigger_check_and_bump(iot_phase, t_curr);
  if (trig_now_phase || force_write) {
    int frame = (!trig_now_conf) && force_write? iot_conf->curr : iot_conf->curr-1;

    gkyl_gyrokinetic_app_write_phase(app, t_curr, frame);
  }
}

int
main(int argc, char **argv)
{
  struct gkyl_app_args app_args = parse_app_args(argc, argv);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Init(&argc, &argv);
  }
#endif

  if (app_args.trace_mem) {
    gkyl_cu_dev_mem_debug_set(true);
    gkyl_mem_debug_set(true);
  }

  struct lbo_relax_ctx ctx = create_ctx(); // Context for initialization functions.

  int cells_x[ctx.cdim], cells_v[ctx.vdim];
  for (int d=0; d<ctx.cdim; d++)
    cells_x[d] = APP_ARGS_CHOOSE(app_args.xcells[d], ctx.cells[d]);
  for (int d=0; d<ctx.vdim; d++)
    cells_v[d] = APP_ARGS_CHOOSE(app_args.vcells[d], ctx.cells[ctx.cdim+d]);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(app_args.use_mpi, app_args.use_gpu, stderr);

  // Electrons.
  struct gkyl_gyrokinetic_species elc = {
    .name = "elc",
    .charge = ctx.charge_elc, .mass = ctx.mass_elc,
    .vdim = ctx.vdim,
    .lower = { ctx.vpar_min_elc_c, ctx.mu_min_elc_c},
    .upper = { ctx.vpar_max_elc_c, ctx.mu_max_elc_c},
    .cells = { cells_v[0], cells_v[1] },
    .polarization_density = ctx.n0,

    .projection = {
      .proj_id = GKYL_PROJ_BIMAXWELLIAN,
      .density = init_density_elc,
      .ctx_density = &ctx,
      .temppar = init_Tpar_elc,
      .ctx_temppar = &ctx,
      .tempperp = init_Tperp_elc,
      .ctx_tempperp = &ctx,
      .upar = init_upar_elc,
      .ctx_upar = &ctx,
      .correct_all_moms = true,
    },

    .collisions = {
      .collision_id = GKYL_LBO_COLLISIONS,
      .den_ref = ctx.n0, // Density used to calculate coulomb logarithm
      .temp_ref = ctx.Te, // Temperature used to calculate coulomb logarithm
      .num_cross_collisions = 1,
      .collide_with = { "ion" },
      .write_diagnostics = true,
    },

    .num_diag_moments = 4,
    .diag_moments = { GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_BIMAXWELLIAN, },
  };

  // Ions.
  struct gkyl_gyrokinetic_species ion = {
    .name = "ion",
    .charge = ctx.charge_ion, .mass = ctx.mass_ion,
    .vdim = ctx.vdim,
    .lower = { ctx.vpar_min_ion_c, ctx.mu_min_ion_c},
    .upper = { ctx.vpar_max_ion_c, ctx.mu_max_ion_c},
    .cells = { cells_v[0], cells_v[1] },
    .polarization_density = ctx.n0,

    .projection = {
      .proj_id = GKYL_PROJ_BIMAXWELLIAN,
      .density = init_density_ion,
      .ctx_density = &ctx,
      .temppar = init_Tpar_ion,
      .ctx_temppar = &ctx,
      .tempperp = init_Tperp_ion,
      .ctx_tempperp = &ctx,
      .upar = init_upar_ion,
      .ctx_upar = &ctx,
      .correct_all_moms = true,
    },

    .collisions = {
      .collision_id = GKYL_LBO_COLLISIONS,
      .den_ref = ctx.n0, // Density used to calculate coulomb logarithm
      .temp_ref = ctx.Ti, // Temperature used to calculate coulomb logarithm
      .num_cross_collisions = 1,
      .collide_with = { "elc" },
      .write_diagnostics = true,
    },

    .num_diag_moments = 4,
    .diag_moments = { GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_BIMAXWELLIAN, },
  };

  // Field.
  struct gkyl_gyrokinetic_field field = {
    .zero_init_field = true, // Don't compute the field at t = 0.
    .is_static = true, // Don't evolve the field in time.
  };

  // Gyrokinetic app.
  struct gkyl_gk app_inp = {
    .name = "gk_lbo_relax_nonuniv_1x2v_p1",

    .cdim = ctx.cdim,
    .lower = { -0.5 * ctx.Lz },
    .upper = {  0.5 * ctx.Lz },
    .cells = { cells_x[0] },

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .sundials_stepper = {
      .relative_tolerance = 1e-7,
      .absolute_tolerance = 1e-12,
//      .max_steps = 100000,
//      .num_stages = 3,
//      .rk_method = GKYL_SUNDIALS_METHOD_LSRK_SSP_S_3,
      .rk_method = GKYL_SUNDIALS_METHOD_LSRK_RKL_2,
//      .max_num_stages = 10,
    //  .dee_relative_tolerance = 0.01,
    //  .dee_max_iter = 1000,
    //  .dee_safety_fac = 1.1,
      .dee_by_gkeyll = false, // Use Gkeyll's dominant eigenvalue estimator (DEE) for STS operator (default: false).
      .dee_relative_tolerance = 1e-5,
      .dee_num_init_warmups = 0,
      .dee_num_succ_warmups = 0,
      .write_diagnostics = true, 
      .dee_frequency = 1, // Frequency of DEE calculation in number of steps (default: 10).
      .print_arkode_stats = true, // Print ARKODE statistics after each step.
    },

    .geometry = {
      .geometry_id = GKYL_GEOMETRY_MAPC2P,
      .world = { 0.0, 0.0 },

      .mapc2p = mapc2p,
      .c2p_ctx = &ctx,
      .bfield_func = bfield_func,
      .bfield_ctx = &ctx
    },

    .num_periodic_dir = 1,
    .periodic_dirs = { 0 },

    .num_species = 2,
    .species = { elc, ion },

    .field = field,

    .parallelism = {
      .use_gpu = app_args.use_gpu,
      .cuts = { app_args.cuts[0] },
      .comm = comm,
    },
  };

  // Create app object.
  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new(&app_inp);

  // Initial and final simulation times.
  int frame_curr = 0;
  double t_curr = 0.0;
  int fpd = ctx.frames_per_decade;
  // Initialize simulation.
  if (app_args.is_restart) {
    struct gkyl_app_restart_status status = gkyl_gyrokinetic_app_read_from_frame(app, app_args.restart_frame);

    if (status.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      gkyl_gyrokinetic_app_cout(app, stderr, "*** Failed to read restart file! (%s)\n",
        gkyl_array_rio_status_msg(status.io_status));
      goto freeresources;
    }

    frame_curr = status.frame;
    t_curr = status.stime;

    gkyl_gyrokinetic_app_cout(app, stdout, "Restarting from frame %d", frame_curr);
    gkyl_gyrokinetic_app_cout(app, stdout, " at time = %g\n", t_curr);

    // Reset the end time and number of frames depending on the last frame.
    switch (frame_curr) {
      case 30:
        ctx.t_end = 0.1/ctx.nu_ion;
        ctx.num_frames = 2*fpd;
	break;
      case 2*30:
        ctx.t_end = 1.0/ctx.nu_ion;
        ctx.num_frames = 3*fpd;
	break;
      case 3*30:
        ctx.t_end = 10.0/ctx.nu_ion;
        ctx.num_frames = 4*fpd;
	break;
      case 4*30:
        ctx.t_end = 100.0/ctx.nu_ion;
        ctx.num_frames = 5*fpd;
	break;
      case 5*30:
        ctx.t_end = 300.0/ctx.nu_ion;
        ctx.num_frames = 6*fpd*3/10;
	break;
    }
    ctx.int_diag_calc_num = fpd*100;
  }
  else {
    gkyl_gyrokinetic_app_apply_ic(app, t_curr);
  }  

  double t_end = ctx.t_end;

  // Create triggers for IO.
  int num_frames = ctx.num_frames, num_int_diag_calc = ctx.int_diag_calc_num;
  struct gkyl_tm_trigger trig_write_conf = { .dt = (t_end-t_curr)/fpd, .tcurr = t_curr, .curr = frame_curr };
  struct gkyl_tm_trigger trig_write_phase = { .dt = (t_end-t_curr)/(ctx.write_phase_freq*fpd), .tcurr = t_curr, .curr = frame_curr};
  struct gkyl_tm_trigger trig_calc_intdiag = { .dt = (t_end-t_curr)/GKYL_MAX2(num_frames, num_int_diag_calc),
    .tcurr = t_curr, .curr = frame_curr };

  // Write out ICs (if restart, it overwrites the restart frame).
  calc_integrated_diagnostics(&trig_calc_intdiag, app, t_curr, false);
  write_data(&trig_write_conf, &trig_write_phase, app, t_curr, false);

  // start, end and initial time-step
  double dt = t_end-t_curr;
  // Initialize small time-step check.
  double dt_init = -1.0, dt_failure_tol = ctx.dt_failure_tol;
  int num_failures = 0, num_failures_max = ctx.num_failures_max;

  long step = 1, num_steps = app_args.num_steps;
  while ((t_curr < t_end) && (step <= num_steps)) {
    if (step == 1 || step % 1000 == 0)
      gkyl_gyrokinetic_app_cout(app, stdout, "Taking time-step %ld at t = %g ...", step, t_curr);

    struct gkyl_update_status status = gkyl_gyrokinetic_update(app, dt);

    if (step == 1 || step % 1000 == 0)
      gkyl_gyrokinetic_app_cout(app, stdout, " dt = %g\n", status.dt_actual);

    if (!status.success) {
      gkyl_gyrokinetic_app_cout(app, stdout, "** Update method failed! Aborting simulation ....\n");
      break;
    }
    t_curr += status.dt_actual;
    dt = status.dt_suggested;

    calc_integrated_diagnostics(&trig_calc_intdiag, app, t_curr, t_curr > t_end);
    write_data(&trig_write_conf, &trig_write_phase, app, t_curr, t_curr > t_end);

    if (dt_init < 0.0) {
      dt_init = status.dt_actual;
    }
    else if (status.dt_actual < dt_failure_tol * dt_init) {
      num_failures += 1;

      gkyl_gyrokinetic_app_cout(app, stdout, "WARNING: Time-step dt = %g", status.dt_actual);
      gkyl_gyrokinetic_app_cout(app, stdout, " is below %g*dt_init ...", dt_failure_tol);
      gkyl_gyrokinetic_app_cout(app, stdout, " num_failures = %d\n", num_failures);
      if (num_failures >= num_failures_max) {
        gkyl_gyrokinetic_app_cout(app, stdout, "ERROR: Time-step was below %g*dt_init ", dt_failure_tol);
        gkyl_gyrokinetic_app_cout(app, stdout, "%d consecutive times. Aborting simulation ....\n", num_failures_max);
        calc_integrated_diagnostics(&trig_calc_intdiag, app, t_curr, true);
        write_data(&trig_write_conf, &trig_write_phase, app, t_curr, true);
        break;
      }
    }
    else {
      num_failures = 0;
    }

    step += 1;
  }

  gkyl_gyrokinetic_app_stat_write(app);
  
  // Fetch simulation statistics.
  struct gkyl_gyrokinetic_stat stat = gkyl_gyrokinetic_app_stat(app);

  gkyl_gyrokinetic_app_cout(app, stdout, "\n");
  gkyl_gyrokinetic_app_cout(app, stdout, "Number of update calls %ld\n", stat.nup);
  gkyl_gyrokinetic_app_cout(app, stdout, "Number of forward-Euler calls %ld\n", stat.nfeuler);
  gkyl_gyrokinetic_app_cout(app, stdout, "Number of RK stage-2 failures %ld\n", stat.nstage_2_fail);
  if (stat.nstage_2_fail > 0) {
    gkyl_gyrokinetic_app_cout(app, stdout, "Max rel dt diff for RK stage-2 failures %g\n", stat.stage_2_dt_diff[1]);
    gkyl_gyrokinetic_app_cout(app, stdout, "Min rel dt diff for RK stage-2 failures %g\n", stat.stage_2_dt_diff[0]);
  }
  gkyl_gyrokinetic_app_cout(app, stdout, "Number of RK stage-3 failures %ld\n", stat.nstage_3_fail);
  gkyl_gyrokinetic_app_cout(app, stdout, "Number of write calls %ld,\n", stat.n_io);
  gkyl_gyrokinetic_app_print_timings(app, stdout);

  freeresources:
  // Free resources after simulation completion.
  gkyl_gyrokinetic_app_release(app);
  gkyl_gyrokinetic_comms_release(comm);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}
