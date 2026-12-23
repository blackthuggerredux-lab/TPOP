#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
static double fun(double x){ return x*x*x*x/(0.25*x*x+x+6.0); }
static double simpson(double a,double b,long long n){
    double h=(b-a)/n, s=fun(a)+fun(b);
    for(long long i=1;i<n;i++) s+=(i&1?4.0:2.0)*fun(a+i*h);
    return s*h/3.0;
}
static long long runge_n(double a,double b,double eps,double *v){
    long long n=2; double s=simpson(a,b,n);
    for(;;){ n*=2; double t=simpson(a,b,n);
        if(fabs(t-s)/15.0<=eps){*v=t; return n;} s=t;
        if(n>(1LL<<30)){fprintf(stderr,"Runge iteration limit\n");exit(2);}
    }
}
static double parallel_simpson(double a,double b,long long n,int threads){
    double h=(b-a)/n, sum=0; omp_set_num_threads(threads);
    #pragma omp parallel for reduction(+:sum) schedule(static)
    for(long long i=0;i<=n;i++){
        double w=(i==0||i==n)?1.0:((i&1)?4.0:2.0);
        sum+=w*fun(a+i*h);
    }
    return sum*h/3.0;
}
int main(int argc,char**argv){
    double a=.4,b=1.,eps=1e-6,ref; long long n=runge_n(a,b,eps,&ref);
    long long bench=n<10000000?10000000:n;
    int reps=argc>1?atoi(argv[1]):3; if(reps<1)reps=1;
    printf("Runge n=%lld reference=%.12f eps=%g\n",n,ref,eps);
    puts("threads,time_sec,result,abs_error");
    int ts[]={2,4,16,32,64};
    for(int k=0;k<5;k++){double total=0,val=0;
        for(int r=0;r<reps;r++){double t=omp_get_wtime();val=parallel_simpson(a,b,bench,ts[k]);total+=omp_get_wtime()-t;}
        printf("%d,%.9f,%.12f,%.3e\n",ts[k],total/reps,val,fabs(val-ref));
    } return 0;
}
