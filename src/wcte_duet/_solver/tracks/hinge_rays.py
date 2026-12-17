"""Direct-light integral and derivatives in centimetres and radians.
The C loop discards only the tails beyond eight local angular resolutions.
Integrated kernels use the same PMT cap and calibration as radiance_view.
"""

import os, sys, ctypes, tempfile, subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from ..views.radiance_view import COEF

src = r"""
#include <math.h>
#include <stdint.h>
#define PI 3.14159265358979323846
static inline double response(double c,double *dc){
    const double z=34.597/53.,q=1.-z*z;
    if (c>=sqrt(q)){*dc=1.;return c;}
    if (c<=-sqrt(q)){*dc=0.;return 0.;}
    double h=sqrt(q-c*c),an=atan2(h,-c*z);
    *dc=(q*an+c*z*h/(1.-c*c))/(PI*q);
    return fmax(0.,(atan2(h,z)-z*h+c*q*an)/(PI*q));
}
/* Each ray sample has 3 coordinates, 3 axis components, angle,
   unresolved angular variance, and length. Each PMT has position and normal. */
void project(int n,int k,int m,double coef,const double *r,const double *p,
             const double *jac,double *out,double *der){
    for(int i=0;i<k;i++,r+=9,jac+=7*m){
        const double st=sin(r[6]),ct=cos(r[6]),width=1.925*1.925+4.;
        const double C=coef*r[8]/pow(2.*PI,1.5);
        if(st<=1.e-9)continue;
        for(int j=0;j<n;j++){
            const double *v=p+6*j;
            double x=v[0]-r[0],y=v[1]-r[1],z=v[2]-r[2];
            double d2=x*x+y*y+z*z;if(d2<1.e-8)continue;
            double ivd=1./sqrt(d2),co=(x*r[3]+y*r[4]+z*r[5])*ivd;
            double V=r[7]+width/d2;
            if((co-ct)*(co-ct)>64.*V)continue;
            co=fmin(1.,fmax(-1.,co));double a=acos(co)-r[6];
            if(a*a>64.*V)continue;
            double c=-(x*v[3]+y*v[4]+z*v[5])*ivd,dc;
            double cap=response(c,&dc);if(cap<=1.e-12)continue;
            double s=C*st*cap*exp(-.5*a*a/V)/((d2+100.)*sqrt(V));
            out[i*n+j]=s;
            if(m==0)continue;
            double k1=s*a/(V*sqrt(fmax(1.e-18,1.-co*co)));
            double k2=s*dc/cap;
            double k3=s*((a*a/V-1.)*width/(d2*V)+2.*d2/(d2+100.));
            double w=(k1*co+k2*c+k3)/d2;
            double h0=w*x+ivd*(k2*v[3]-k1*r[3]);
            double h1=w*y+ivd*(k2*v[4]-k1*r[4]);
            double h2=w*z+ivd*(k2*v[5]-k1*r[5]);
            double h3=ivd*k1*x,h4=ivd*k1*y,h5=ivd*k1*z;
            double h6=s*(a/V+ct/st);
            double *J=der+j*m;
            for(int l=0;l<m;l++)
                J[l]+=h0*jac[l]+h1*jac[l+m]+h2*jac[l+2*m]+h3*jac[l+3*m]
                     +h4*jac[l+4*m]+h5*jac[l+5*m]+h6*jac[l+6*m];
        }
    }
}
"""


def compile_projector(source: Path, target: Path) -> None:
    """Use the configured compiler first. Some Apple SDKs outpace the linker.

    If the default macOS SDK cannot link libm, retry other SDKs installed
    alongside it. Keep the choice local to the compiler subprocess.
    """
    apple = sys.platform == "darwin"
    flags = ["clang" if apple else "gcc", "-O3", "-std=c99", "-fPIC"]
    mode = "-dynamiclib" if apple else "-shared"

    def build(extra):
        return subprocess.run(
            [*flags, mode, *extra, str(source), "-o", str(target), "-lm"],
            capture_output=True,
            text=True,
        )

    result = build([])
    if apple and result.returncode:
        path = subprocess.run(
            ["xcrun", "--sdk", "macosx", "--show-sdk-path"],
            capture_output=True,
            text=True,
        )
        if not path.returncode and path.stdout.strip():
            default = Path(path.stdout.strip()).resolve()
            sdks = {d.resolve() for d in default.parent.glob("MacOSX*.sdk") if d.is_dir()}
            for sdk in sorted(sdks, reverse=True):
                result = build(["-isysroot", str(sdk)])
                if not result.returncode:
                    break
    if result.returncode:
        raise RuntimeError(f"Could not compile the WCTE diagnostic optics kernel. {result.stderr}")


@lru_cache(1)
def engine():
    with tempfile.TemporaryDirectory(prefix="wcte-rays-", dir=os.environ.get("SLURM_TMPDIR")) as d:
        c = Path(d) / "rays.c"
        c.write_text(src)
        lib = Path(d) / "rays.so"
        compile_projector(c, lib)
        f = ctypes.CDLL(str(lib)).project
        f.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double] + [ctypes.c_void_p] * 5
        f.restype = None
        return f


def project(p, r, jac=None):
    n = len(p)
    k = len(r)
    m = jac.shape[2] if jac is not None else 0
    p = np.ascontiguousarray(p, dtype="d")
    r = np.ascontiguousarray(r, dtype="d")
    assert p.shape == (n, 6) and r.shape == (k, 9)
    if jac is None:
        jac = np.empty((k, 7, 0))
    jac = np.ascontiguousarray(jac, dtype="d")
    assert jac.shape == (k, 7, m)
    ans = np.zeros((k, n))
    J = np.zeros((n, m))
    engine()(n, k, m, COEF, *(v.ctypes.data for v in (r, p, jac, ans, J)))
    return ans, J
