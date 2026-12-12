// Optional O(N) per frequency CPU backend. Real singlet chain, periodic, N>=3.
// For z=i*w invert only on-site blocks of zI-H_BdG. Hold site N-1 as a
// border during elimination so that the wrap bond is included exactly.
#include <complex>
#include <vector>
using c = std::complex<double>;
struct M { c a,b,c0,d; };
static M operator+(M x,M y){return {x.a+y.a,x.b+y.b,x.c0+y.c0,x.d+y.d};}
static M operator*(M x,M y){return {x.a*y.a+x.b*y.c0,x.a*y.b+x.b*y.d,
                                    x.c0*y.a+x.d*y.c0,x.c0*y.b+x.d*y.d};}
static M tr(M x){return {x.a,x.c0,x.b,x.d};} // transpose, not adjoint
static M inv(M x){c r=1./(x.a*x.d-x.b*x.c0);return {r*x.d,-r*x.b,-r*x.c0,r*x.a};}
static M neg(M x){return {-x.a,-x.b,-x.c0,-x.d};}
extern "C" void anomalous(int N,int nf,const double* xi,const double* b,
    const double* delta,const double* omega,const double* weights,double* F){
    std::vector<M> B(N),T(N),U(N);
    auto bond=[&](int i)->M{return {b[i],0.,0.,-b[i]};};
    for(int i=0;i<N;i++)F[i]=0.;
    for(int j=0;j<nf;j++){
        c z(0.,omega[j]);
        auto diag=[&](int i)->M{return {z-xi[i],-delta[i],-delta[i],z+xi[i]};};
        M D=diag(0), J=bond(N-1), R=diag(N-1);
        for(int i=0;i<N-1;i++){
            B[i]=inv(D); U[i]=neg(B[i]*J);
            R=R+tr(J)*U[i];
            if(i<N-2){
                M C=bond(i);
                T[i]=neg(B[i]*C);
                D=diag(i+1)+C*T[i];
                J=C*U[i];
                if(i==N-3)J=J+bond(N-2);
            } else T[i]=M{};
        }
        M G=inv(R), next{}, cross{};
        F[N-1]-=weights[j]*G.b.real();
        for(int i=N-2;i>=0;i--){
            M term=T[i]*cross;
            M edge=term+U[i]*G;
            M site=B[i]+(T[i]*next+U[i]*tr(cross))*tr(T[i])+edge*tr(U[i]);
            F[i]-=weights[j]*site.b.real();
            cross=edge; next=site;
        }
    }
}
