from math import exp
from time import perf_counter

from pyquda import init
from pyquda.action import GaugeAction, CloverWilsonAction
from pyquda.enum_quda import QudaVerbosity
from pyquda.smd import GHMC, SMD
from pyquda_utils import core
from pyquda_utils.hmc_param import (
    fermionRationalParam as rationalParam,
    symanzikTreeGaugeLoopParam as loopParam,
)

beta, u_0 = 7.4, 0.890
clover_csw = 1 / u_0**3
tol, maxiter = 1e-6, 1000
t = 1.0
n_steps = 5

init(grid_size=[1, 1, 1, 1], latt_size=[4, 4, 4, 8])
core.init([1, 1, 1, 1], resource_path=".cache/quda", enable_force_monitor=True)
latt_info = core.LatticeInfo([4, 4, 4, 8], t_boundary=-1, anisotropy=1.0)

monomials = [
    GaugeAction(latt_info, loopParam(u_0), beta),
    CloverWilsonAction(latt_info, rationalParam(2, 12, 15, 7e-4, 32, 50), 0.3, 2, tol, maxiter, clover_csw),
    CloverWilsonAction(latt_info, rationalParam(1, 12, 15, 7e-4, 32, 50), 0.5, 1, tol, maxiter, clover_csw),
]

gauge = core.LatticeGauge(latt_info)

ghmc = GHMC(latt_info, monomials, integrator=core.INT_3G1F(n_steps))
ghmc.setFermionVerbosity(QudaVerbosity.QUDA_SILENT)
ghmc.initialize(10086, gauge)

smd = SMD(latt_info, monomials, integrator=core.INT_3G1F(n_steps))
smd.setFermionVerbosity(QudaVerbosity.QUDA_SILENT)
smd.initialize(10086, gauge)

for i in range(5):
    s = perf_counter()
    accept = ghmc.step(t, alpha=0.9)
    plaq = ghmc.plaquette()
    print(
        f"GHMC step {i + 1} accept={accept} plaq={plaq} "
        f"time={perf_counter() - s:.3f} secs"
    )

for i in range(5):
    s = perf_counter()
    smd.step(t, alpha=0.9)
    plaq = smd.plaquette()
    print(
        f"SMD step {i + 1} plaq={plaq} time={perf_counter() - s:.3f} secs"
    )
