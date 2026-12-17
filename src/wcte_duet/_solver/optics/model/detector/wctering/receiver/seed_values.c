/* Reproduce the scalar Fir starting-point integral, one PMT in each lane. */
#include "charged_receiver.h"
#include <stdlib.h>
#ifdef ORDERED_MATH
#define MATH_LANES LANES
#include "ordered_math.h"
#include "acos_inline.h"

static inline void seed_cap_and_slope(Vec mu, const double *coefficients, size_t count,
                                       double low, double step, Vec *value, Vec *derivative) {
    const double z = 34.597/53., limit = sqrt(1.-z*z);
    const Vec interpolated = (Vec)((mu > fill(low)) & (mu < fill(low+step*count)));
    const Vec front = (Vec)(mu >= fill(limit));
    *value = choose(front, mu, fill(0.));
    if (derivative) *derivative = choose(front, fill(1.), fill(0.));
    if (any_lane(interpolated)) {
        const Vec grid = minimum(maximum((mu-low)/step, fill(0.)), fill(count-1.));
#if LANES == 8
        const __m512i j = _mm512_cvttpd_epi64(grid);
        const __m512i row = _mm512_mullo_epi64(j, _mm512_set1_epi64(6));
        const Vec t = (mu-table_fma(_mm512_cvtepi64_pd(j),fill(step),fill(low)))/step;
#define COEFF(k) _mm512_i64gather_pd(row, coefficients+(k), 8)
#else
        const __m128i j = _mm256_cvttpd_epi32(grid);
        const __m128i row = _mm_mullo_epi32(j, _mm_set1_epi32(6));
        const Vec t = (mu-table_fma(_mm256_cvtepi32_pd(j),fill(step),fill(low)))/step;
#define COEFF(k) _mm256_i32gather_pd(coefficients+(k), row, 8)
#endif
        const Vec a = COEFF(0), b = COEFF(1), c = COEFF(2);
        const Vec d = COEFF(3), e = COEFF(4), f = COEFF(5);
#undef COEFF
        *value = choose(interpolated, table_fma(t,table_fma(t,table_fma(t,table_fma(t,table_fma(t,f,e),d),c),b),a), *value);
        if (derivative) {
            const Vec slope = (b+t*(2.*c+t*(3.*d+t*(4.*e+5.*t*f))))/step;
            *derivative = choose(interpolated, slope, *derivative);
        }
    }
    const Vec grazing = (Vec)((mu > fill(-limit)) & (mu < fill(limit)));
    const int boundary = any_lane(choose(interpolated, fill(0.), grazing));
    if (boundary) {
        for (size_t lane = 0; lane < LANES; ++lane) {
            if (!(boundary & (1 << lane))) continue;
            double y, slope;
            cap_at(mu[lane], coefficients, count, low, step, &y, derivative ? &slope : NULL);
            (*value)[lane] = y;
            if (derivative) (*derivative)[lane] = slope;
        }
    }
}


int seed_values(size_t nr,size_t nn,const double *pos,const double *normal,
                const double *points,const double *axes,const double *emission,
                const double *weight,const double *table,size_t count,
                double low,double step,double *out) {
    double *edge=malloc(2*nn*sizeof(double));
    if (!edge && nn) return -1;
    for(size_t j=0;j<nn;j++) {
        const double *e=emission+9*j;
        double width=12.*sqrt(e[6]);
        edge[2*j]=cos(fmin(M_PI,e[0]+width));
        edge[2*j+1]=cos(fmax(0.,e[0]-width));
    }
    for(size_t i=0;i<nr;i+=LANES) {
        size_t n=nr-i<LANES ? nr-i : LANES;
        Vec p[3],norm[3],sum=fill(0.);
        for(int k=0;k<3;k++) {
            p[k]=read_column(pos,i,n,k);
            norm[k]=read_column(normal,i,n,k);
        }
        for(size_t j=0;j<nn;j++) {
            const double *e=emission+9*j,*a=axes+3*j,*b=points+3*j;
            if(e[1]==0.) continue;
            Vec dx=p[0]-b[0],dy=p[1]-b[1],dz=p[2]-b[2];
            Vec d=maximum(fill(1.e-9),square_root(table_fma(dz,dz,table_fma(dx,dx,dy*dy))));
            Vec rx=dx/d,ry=dy/d,rz=dz/d;
            Vec co=table_fma(rz,fill(a[2]),table_fma(rx,fill(a[0]),ry*fill(a[1])));
            Vec on=(Vec)((co>=fill(edge[2*j])) & (co<=fill(edge[2*j+1])));
            if (!any_lane(on)) continue;
            Vec mu=-table_fma(norm[2],rz,table_fma(norm[0],rx,norm[1]*ry)),acc;
            seed_cap_and_slope(mu,table,count,low,step,&acc,NULL);
            Vec den=table_fma(d,d,fill(10000.));
            Vec angle=ordered_acos(choose(on,minimum(fill(1.-1.e-10),maximum(fill(-1.+1.e-10),co)),fill(.7)));
            Vec delta=angle-e[0];
            Vec angular=ordered_exp((fill(-.5)*(delta*delta))/fill(e[6]));
            Vec value=(angular*maximum(fill(1.e-30),acc/den))*fill(e[1]);
            sum=choose(on,table_fma(fill(weight[j]),value,sum),sum);
        }
        for(size_t k=0;k<n;k++) out[i+k]=sum[k];
    }
    free(edge);
    return 0;
}
#endif
