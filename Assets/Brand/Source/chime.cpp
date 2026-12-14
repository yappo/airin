// Airin: a cast-iron Japanese wind chime. All coordinates are in a 1000-unit
// design space. The camera looks down the Z axis, with Y increasing downwards.
// No bitmaps, fonts, third-party models or material libraries are used.
#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
using std::max;
using std::min;
using std::vector;
constexpr double pi = 3.141592653589793, tau = 2*pi;
inline double sat(double a) {return std::clamp(a,0.,1.);}
inline double sm(double a,double b,double x){
    double t=sat((x-a)/(b-a)); return t*t*(3-2*t);
}
inline double frac(double a){return a-std::floor(a);}
struct V {
    double x=0,y=0,z=0;
    V operator+(V b) const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const{return {x-b.x,y-b.y,z-b.z};}
    V operator-() const{return {-x,-y,-z};}
    V operator*(V b) const{return {x*b.x,y*b.y,z*b.z};}
    V operator*(double a) const{return {x*a,y*a,z*a};}
    V operator/(double a) const{return *this*(1/a);}
    V& operator+=(V b){return *this=*this+b;}
    double operator[](int i) const {return i==0 ? x : (i==1 ? y : z);}
};
const V white={1,1,1}, toward={0,0,1};
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline double length(V a){return sqrt(dot(a,a));}
inline V unit(V a){return a/max(1.e-15,length(a));}
inline V lower(V a,V b){return {min(a.x,b.x),min(a.y,b.y),min(a.z,b.z)};}
inline V upper(V a,V b){return {max(a.x,b.x),max(a.y,b.y),max(a.z,b.z)};}
template<class T> T mix(T a,T b,double t){return a*(1-t)+b*t;}
template<class T> T bez(T a,T b,T c,T d,double t) {
    double s=1-t;return a*(s*s*s)+b*(3*s*s*t)+c*(3*s*t*t)+d*(t*t*t);
}
inline uint32_t hashBits(uint32_t x){
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);
}
inline double rand01(uint32_t h){return hashBits(h)*(1./4294967296.);}
double noise(double x,double y){
    double a=frac(x),b=frac(y);a=a*a*(3-2*a);b=b*b*(3-2*b);
    uint32_t h=uint32_t(int(floor(x)))*1664525u+uint32_t(int(floor(y)))*1013904223u;
    return mix(mix(rand01(h),rand01(h+1664525u),a),
               mix(rand01(h+1013904223u),rand01(h+1013904223u+1664525u),a),b)-.5;
}

enum Surface{castIron,arare,polishedIron,inside,hemp,cord,washi,cutEdge};
struct Point {V p,n;double u,v;};
struct Face {
    Point a,b,c;
    Surface surface;
    V center() const {return (a.p+b.p+c.p)/3;}
};
vector<Face> faces;
template<class F> void mesh(Surface surface,int nu,int nv,F point){
    vector<Point> ring((nu+1)*(nv+1));
    for(int j=0;j<=nv;j++)for(int i=0;i<=nu;i++){
        double u=double(i)/nu,v=double(j)/nv,du=1.e-5;
        V p=point(u,v);
        auto tu=point(u+du,v)-point(u-du,v),tv=point(u,v+du)-point(u,v-du);
        ring[(nu+1)*j+i]={p,unit(cross(tu,tv)),u,v};
    }
    auto add=[&](Point a,Point b,Point c){
        if(length(cross(a.p-b.p,a.p-c.p))>1e-10)faces.push_back({a,b,c,surface});
    };
    for(int j=0;j<nv;j++)for(int i=0;i<nu;i++){
        auto k=j*(nu+1)+i;
        add(ring[k],ring[k+1],ring[k+nu+2]);
        add(ring[k],ring[k+nu+2],ring[k+nu+1]);
    }
}
struct Ray {
    V o,d,inv;
    Ray(V origin,V direction):o(origin),d(direction){
        auto recip=[](double d){return std::abs(d)<1e-13?1.e17:1./d;};
        inv={recip(d.x),recip(d.y),recip(d.z)};
    }
};
struct Hit {
    double t=1e8, u=0, v=0;const Face* face=nullptr;
    void test(const Face& f,const Ray& ray) {
        auto e1=f.b.p-f.a.p,e2=f.c.p-f.a.p,q=cross(ray.d,e2);
        double k=dot(e1,q);if(std::abs(k)<1.e-10)return;
        auto d=ray.o-f.a.p; double s=dot(d,q)/k;
        if(s<0||s>1)return;
        auto r=cross(d,e1);
        double b=dot(ray.d,r)/k;if(b<0||s+b>1)return;
        double a=dot(e2,r)/k;
        if(a>0.015 && a<t){t=a;u=s;v=b;face=&f;}
    }
    Point get()const{
        auto &a=face->a,&b=face->b,&c=face->c;
        double w=1-u-v;
        return {a.p*w+b.p*u+c.p*v,unit(a.n*w+b.n*u+c.n*v),a.u*w+b.u*u+c.u*v,a.v*w+b.v*u+c.v*v};
    }
};
struct Node {
    V lo,hi;
    int start,end,left=-1,right=-1,axis=0;
    bool intersects(const Ray& ray,double limit)const{
        V v=(lo-ray.o)*ray.inv,u=(hi-ray.o)*ray.inv;
        V a=lower(v,u), b=upper(v,u);
        return max(0.,max(a.x,max(a.y,a.z)))<=min(limit,min(b.x,min(b.y,b.z)));
    }
};
vector<Node> tree;
int build(int a,int b) {
    V lo={1e9,1e9,1e9},hi=-lo;
    for(int i=a;i<b;i++)for(V p:{faces[i].a.p,faces[i].b.p,faces[i].c.p}){
        lo=lower(lo,p); hi=upper(hi,p);
    }
    int idx=int(tree.size());
    tree.push_back({lo-white*.0001,hi+white*.0001,a,b});
    if(b-a>6){
        V extent=hi-lo;
        int axis=extent.x>extent.y?0:1;
        if(extent.z>extent[axis])axis=2;
        int m=(a+b)/2;
        std::nth_element(faces.begin()+a,faces.begin()+m,faces.begin()+b,[=](const Face& f,const Face& g){return f.center()[axis]<g.center()[axis];});
        int left=build(a,m),right=build(m,b);
        tree[idx].left=left;tree[idx].right=right;tree[idx].axis=axis;
    }
    return idx;
}
template<bool shadow=false> bool trace(const Ray& ray,Hit& hit,int k=0) {
    auto &n=tree[k];if(!n.intersects(ray,hit.t))return false;
    if(n.left<0){
        for(int i=n.start;i<n.end;i++){
            hit.test(faces[i],ray);
            if(shadow && hit.face)return true;
        }
    }else{
        bool rev=ray.d[n.axis]<0;
        if(trace<shadow>(ray,hit,rev?n.right:n.left)&&shadow)return true;
        trace<shadow>(ray,hit,rev?n.left:n.right);
    }
    return hit.face;
}

// A slightly tilted axis exposes the hollow underside of the bell.
const V origin={480,537,0};
constexpr double tilt=14*pi/180., pitch=14*pi/180.;
const V X={cos(tilt),-sin(tilt),0};
const V Y={sin(tilt)*cos(pitch),cos(tilt)*cos(pitch),sin(pitch)};
const V Z=cross(X,Y);
V place(double x,double y,double z){return origin+X*x+Y*y+Z*z;}
V radial(double a){return X*sin(a)+Z*cos(a);}
void lathe(Surface material,V a,V b,V c,V d,int n=8) {
    mesh(material,168,n,[=](double u,double v){
        auto p=bez(a,b,c,d,v);
        return origin+Y*p.y+radial(tau*u)*p.x;
    });
}
void torus(Surface material,V c,V x,V y,double major,double minor){
    auto z=unit(cross(x,y));
    mesh(material,64,24,[=](double u,double v){
        return c+(x*cos(tau*u)+y*sin(tau*u))*(major+minor*cos(tau*v))+z*(minor*sin(tau*v));
    });
}
void knot(Surface mat,V o,V dir,double r,double h){
    V x=unit(cross(dir,{0,0,1})),z=unit(cross(x,dir));
    mesh(mat,64,36,[=](double u,double v){
        return o+(x*cos(u*tau)+z*sin(u*tau))*(r*sin(pi*v))+dir*(h*cos(pi*v));
    });
}
void cable(Surface mat,V a,V b,V c,V d,double r){
    mesh(mat,18,22,[=](double u,double v){
        V p=bez(a,b,c,d,v),y=unit(bez(a,b,c,d,v+.00001)-bez(a,b,c,d,v-.00001));
        V x=unit(cross(y,toward)),z=cross(x,y);
        return p+(x*cos(tau*u)+z*sin(tau*u))*(r*(1+.028*cos(tau*(3*u+v*11))));
    });
}
// One continuous cast surface. The shoulder runs into the eye and the
// lower hemisphere rolls in towards a narrow, softly rounded mouth.
const V shoulder{38,-331}, waist{229,-139}, foot{167,-13};
V dome(double t){
    if(t<=.63)return bez(shoulder,V{146,-318},V{229,-246},waist,t/.63);
    return bez(waist,V{229,-84},V{202,-37},foot,(t-.63)/.37);
}
void bell(){
    V loopX=unit(X*.945-Z*.326);
    torus(polishedIron,place(0,-362,0),loopX,Y,29.5,12.0);
    lathe(polishedIron,{0,-350},{19,-350},{26,-349},{30,-345});
    lathe(castIron,{30,-345},{35,-341},{31,-332},shoulder);
    lathe(castIron,shoulder,{146,-318},{229,-246},waist,64);
    lathe(castIron,waist,{229,-84},{202,-37},foot,40);

    // Offset alternate rings of arare. Adjust the stud count on each
    // ring so that the spacing stays consistent as the bell tapers.
    int row=0;
    for(double t:{.068,.144,.221,.299,.377,.454,.531,.608,.686,.765,.844,.919}){
        V p=dome(t),tng=unit(dome(t+.0001)-dome(t-.0001));
        int count=int(std::round(tau*p.x/35.9));
        for(int k=0;k<count;k++){
            double th=tau*(k+(row%2==0?.5:0.))/count;
            V r=radial(th),s=X*cos(th)-Z*sin(th),n=r*tng.y-Y*tng.x,tan=r*tng.x+Y*tng.y;
            V loc=origin+Y*p.y+r*p.x;
            if(n.z<-.3)continue;
            double rad=10.9-2.25*pow(1.-t,4)-1.65*pow(t,6);
            mesh(arare,20,8,[=](double u,double v){
                double l=pi*.5*v;
                return loc+(s*cos(u*tau)+tan*sin(u*tau))*(rad*cos(l))+n*(rad*.84*sin(l)-1.1);
            });
        }
        row++;
    }
    lathe(polishedIron,foot,{165,-11},{167,-8},{168,-5});
    lathe(polishedIron,{168,-5},{170,.5},{165,4},{158,4});
    lathe(polishedIron,{158,4},{152,4},{150,2},{149,-2});
    lathe(inside,{149,-2},{147,-5},{149,-11},{153,-15});
    lathe(inside,{153,-15},{287,-168},{154,-308},{.01,-308},48);
}
V sheet(double u,double v){
    V top=bez(V{568,601,95},V{639,721,185},V{703,567,6},V{829,607,24},v);
    V bottom=bez(V{439,682,105},V{552,887,215},V{697,722,77},V{805,765,96},v);
    return mix(top,bottom,u)+V{-4,-7,24}*(sin(u*pi)*sin(v*pi*1.65+.88));
}
void pendant(){
    // Only the braided cord is visible between the bell and the paper.
    V eye=sheet(.5,.056);
    cable(cord,place(0,-218,0),{447,445,23},{482,564,122},eye+V{0,2,5},5.8);
    mesh(washi,26,108,sheet);
    for(int side=0;side<4;side++)
        mesh(cutEdge,104,1,[=](double u,double v){
            return (side<2?sheet(double(side),u):sheet(u,double(side-2)))+V{0,1,-3.5}*v;
        });
    auto x=unit(sheet(.51,.056)-sheet(.49,.056));
    auto y=unit(sheet(.5,.066)-sheet(.5,.046));
    torus(hemp,eye+V{0,0,2},x,y,9.3,2.6);
    knot(cord,eye+V{0,0,3},unit({.30,.93,.09}),6.8,7.6);
}

const V sunlight=unit({-.58,-.72,.65});
inline double lobe(V n,V h,double k){return pow(max(0.,dot(n,h)),k);}
inline double key(V n){return sat(dot(n,sunlight));}
double shadowFactor(V pos,V normal,uint32_t seed) {
    V L=sunlight+V{rand01(seed)-.5,rand01(seed+1)-.5,rand01(seed+2)-.5}*.61;
    if(dot(normal,L)<0.015)return .85;
    Hit hit;
    return trace<true>(Ray(pos+normal*.15,L),hit)?.21:1.;
}
double occlusion(V pos,V normal,uint32_t seed, double reach) {
    double a=tau*rand01(seed+11),z=rand01(seed+13)*2-1,r=sqrt(max(0.,1-z*z));
    V d=unit(normal+V{r*cos(a),r*sin(a),z});
    Hit hit;hit.t=reach;
    trace(Ray(pos+normal*.15,d),hit);
    return hit.face?sm(.0,1.,hit.t/reach):1.;
}
V highlight(V n,double rough) {
    static auto a=unit({-.46,-.52,.82}),b=unit({-.82,.13,.645}),c=unit({.86,-.23,.605});
    return V{.99,1.,.98}*(lobe(n,a,70*rough)*.38+lobe(n,a,355*rough)*.32)+
           V{.56,.95,1.0}*lobe(n,b,215*rough)*.34+V{.92,.97,1.}*lobe(n,c,96*rough)*.55;
}
V castMetal(V n,V p,Surface s,double ao,double shadow) {
    double x=p.x+.24*p.z,y=p.y-.27*p.z;
    double grain=noise(x*1.65,y*1.65)*.68+noise(x*.68+11,y*.68)*.43+noise(x*.30,y*.30)*.24;
    double mottling=noise(x*.042+53,y*.045)*.6+noise(x*.132,y*.128)*.4;
    double rough=s==castIron?.196:(s==arare?.114:.095);
    V q=unit(n+V{grain,noise(x+130,y+205),noise(x*.7,y)}*rough);
    double light=sat((dot(q,sunlight)+.34)/1.34)*(.50+.50*shadow);
    double patina=grain*.16+mottling*.17;
    V c=mix(V{.082,.195,.398},V{.161,.354,.642},sat(light*1.62+patina));
    c=mix(c,V{.332,.587,.865},sm(.5,1.13,light+patina*.7));
    c+=V{.051,.086,.155}*sat(q.x*.85-q.y*.27);
    if(s==polishedIron)c=c*.84;
    if(s==arare)c+=V{.013,.029,.042};
    c+=highlight(q,s==polishedIron?.92:.59)*(.43*shadow+.14);
    c+=V{.255,.48,.833}*lobe(q,unit({.94,-.37,-.05}),28)*.79;
    c+=V{.45,.69,.97}*lobe(q,unit({-.98,.14,.13}),30)*.57;
    double rim=pow(1-sat(n.z),3.8);
    c+=V{.52,.75,1.0}*(rim*(.48-.21*n.y));
    // Pale yellow light from the paper, visible under the lip.
    c+=V{.82,.78,.32}*(lobe(q,unit({.39,.86,.23}),19)*.28);
    c+=white*(grain*.098);
    V local=p-origin;
    if(s==castIron||s==arare) {
        double crown=sm(38.,78.,length(V{dot(local,X),dot(local,Z),0.}));
        c=c*(.68+.32*crown);
    }
    return c*(.62+.38*ao);
}
V paper(V n,V p,double u,double v,double ao,double shadow) {
    double light=key(n);
    double fibers=.037*noise(p.x*1.52,p.y*1.33)+.027*noise(u*73,v*52)+.032*noise(u*272,v*92);
    double f=.18+.42*light+.23*cos(v*tau*1.26-.47)+.17*(1.-u);
    V c=mix(V{.904,.8575,.5785},V{.999,.9735,.7645},sm(.015,.55,f));
    c=mix(c,V{1.,.995,.8755},sm(.50,1.,f));
    c+=V{.0215,.021,.030}*sm(.74,1.,v);
    c+=V{.13,.19,.37}*(.21*pow(1.-u,3));
    // The tip of the paper has a pair of unprinted curves.
    double t=v-.752-.086*cos(u*pi*.87+.18);
    double wave=sm(.014,.009,std::abs(t))+sm(.007,.004,std::abs(t-.039));
    c=mix(c,V{1.,1.,.9795}*(.8725+.158*f),sat(wave)*.86);
    c+=white*fibers;
    double edge=sm(.009,0.,min(u,1.-u))*.34+sm(.007,.0,min(v,1.-v))*.28;
    c=mix(c,V{1.,1.,.9355},edge);
    c+=V{.014,.019,.0245}*lobe(n,unit({-.33,-.45,1}),20);
    return c*(.75+.25*ao)*(.84+.16*shadow);
}
V shade(const Hit& hit,uint32_t seed) {
    Point a=hit.get();V p=a.p,n=a.n;
    if(n.z<0)n=-n;
    const auto mat=hit.face->surface;
    const double shadow=shadowFactor(p,n,seed);
    double ao=occlusion(p,n,seed,mat==castIron?30.:44.);
    switch(mat) {
    case washi:return paper(n,p,a.u,a.v,ao,shadow);
    case cutEdge:return V{.829,.786,.509}*(.84+key(n)*.32);
    case hemp:return V{.770,.7325,.4485}*(.74+key(n)*.54)*ao;
    case cord:{
        double f=sat(.31+.80*key(n)+.105*cos(tau*(a.v*38.+a.u*6.)));
        return mix(V{.017,.032,.087},V{.181,.30,.45},f)*(.55+.45*ao)*(.71+.29*shadow)+highlight(n,.42)*.13;
    }
    case inside:{
        double h=dot(Y,p-origin);
        V col=mix(V{.026,.045,.109},V{.091,.190,.365},sm(-133.,3.,h));
        col+=V{.22,.23,.18}*(sm(-15.,3.,h)*.58);
        col+=V{.032,.072,.130}*sm(.12,.96,n.x);
        col+=V{.085,.077,.018}*sm(240.,20.,length(p-V{530,620,-40}));
        return col*(.76+.24*ao)+white*(noise(p.x*.57,p.y*.55)*.041);
    }
    case castIron:case arare:case polishedIron:return castMetal(n,p,mat,ao,shadow);
    }
    return {};
}
struct Pixel {V color;double alpha=0;};
using Frame=vector<Pixel>;
template<class F> void parallel(int rows,F paint) {
    std::atomic<int> next{0};
    vector<std::thread> pool;
    for(unsigned i=0;i<std::clamp(std::thread::hardware_concurrency(),2u,8u);i++)
        pool.emplace_back([&]{for(;;){int r=next++;if(r>=rows)return;paint(r);}});
    for(auto& th:pool)th.join();
}
Frame render(int w,int samples){
    Frame out(w*w);
    parallel(w,[&](int y){
        for(int x=0;x<w;x++){
            V c;int count=0;
            if(x<.13*w||x>.88*w||y<.13*w||y>.86*w)continue;
            for(int j=0;j<samples;j++)for(int i=0;i<samples;i++){
                uint32_t seed=hashBits(hashBits(y*w+x)+uint32_t(i+j*samples)*24593);
                double px=(x+(i+.5+(rand01(seed+41)-.5)*.67)/samples)*1000./w;
                double py=(y+(j+.5+(rand01(seed+43)-.5)*.67)/samples)*1000./w;
                Hit h;
                if(trace(Ray({px,py,700},{0,0,-1}),h)){
                    c+=lower(white,upper(V{},shade(h,seed))); count++;
                }
            }
            if(count)out[y*w+x]={c/count,double(count)/(samples*samples)};
        }
    });return out;
}

// Separable shadow filters. Their footprints are specified in design units.
struct Shadow {
    int w;
    vector<double> mask;
    Shadow(const Frame& f,int width,double radius):w(width),mask(w*w){
        for(int i=0;i<w*w;i++)mask[i]=f[i].alpha;
        int r=max(1,int(w*radius/1000.));vector<double> temp(w*w);
        for(int k=0;k<6;k++){
            parallel(w,[&](int y){
                double s=0;for(int i=-r;i<w;i++){
                    if(i+r<w)s+=mask[y*w+i+r];
                    if(i-r-1>=0)s-=mask[y*w+i-r-1];
                    if(i>=0)temp[i*w+y]=s/(2*r+1);
                }
            });
            swap(temp,mask);
        }
    }
    double at(double x,double y)const{
        int i=int(x*w/1000.),j=int(y*w/1000.);
        return (i>=0&&j>=0&&i<w&&j<w)?mask[i+j*w]:0.;
    }
};
// Continuous corner transition, with flat edges above and below.
double tileDistance(double x,double y){
    double a=std::abs(x-500.),b=std::abs(y-500.);
    double r=233.,p=2.56;
    a-=402.-r;b-=402.-r;
    if(a<0||b<0)return max(a,b)-r;
    return pow(pow(a,p)+pow(b,p),1./p)-r;
}
double spot(double x,double y,double x0,double y0,double w,double h){
    double a=(x-x0)/w,b=(y-y0)/h;
    return exp(-(a*a+b*b));
}
Frame porcelain(const Frame& f,int w){
    Shadow s1(f,w,8.5),s2(f,w,24),s3(f,w,56);
    Frame out(w*w);
    parallel(w,[&](int j){
        for(int i=0;i<w;i++){
            int k=j*w+i;
            double x=(i+.5)*1000./w,y=(j+.5)*1000./w,d=tileDistance(x,y);
            double coverage=sm(.66,-.66,d*w/1000.);
            double sh=max(0.,tileDistance(x,y-9));
            double shadow=.128*exp(-sh*sh/410.)+.102*exp(-sh*sh/54.);
            V ink={.035,.09,.16};
            if(coverage<=0.){if(shadow>1./510.)out[k]={ink,shadow};continue;}
            V c=mix(V{.985,.999,1.},V{.622,.806,.904},sat(.84*(y-98.)/804+.25*(x-98.)/804.-.03));
            c+=V{.008,.047,.013}*spot(x,y,714,222,388,316);
            c+=V{.053,.063,.032}*spot(x,y,143,610,336,441);
            c+=V{.154,.088,.063}*spot(x,y,708,779,320,209);
            c=mix(c,V{.144,.376,.472},s3.at(x-17,y-36)*.27);
            c=mix(c,V{.064,.211,.385},s2.at(x-12,y-24)*.33);
            c=mix(c,V{.052,.142,.249},s1.at(x-4,y-10)*.20);
            c+=V{.073,.048,-.012}*spot(x,y,665,787,222,109);
            // Frosted enamel bevel, with a fine overhead reflection.
            double nx=(tileDistance(x+1,y)-tileDistance(x-1,y))*.5;
            double ny=(tileDistance(x,y+1)-tileDistance(x,y-1))*.5;
            double towardsKey=sm(-1.,1.,-.52*nx-.86*ny);
            double depth=-d;
            c=mix(c,V{.15,.35,.61},(.09+.18*(1.-towardsKey))*exp(-depth/11.));
            c=mix(c,white,(.48+.45*towardsKey)*exp(-pow((depth-3.6)/2.9,2)));
            c+=white*(.045*exp(-depth/58.)*towardsKey);
            c+=white*(.004*noise(i*2.,j*2.));
            c=mix(c,f[k].color,f[k].alpha);
            double a=coverage+shadow*(1-coverage);
            out[k]={mix(ink,c,coverage/a),a};
        }
    });
    return out;
}
void writePNG(const char* path,const Frame& f,int w) {
    vector<uint8_t> buf(w*w*4);
    for(int i=0;i<w*w;i++){
        auto& px=f[i];for(int ch=0;ch<3;ch++)buf[i*4+ch]=std::lround(sat(px.color[ch])*255.);
        buf[i*4+3]=std::lround(sat(px.alpha)*255.);
    }
    auto cs=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    auto provider=CGDataProviderCreateWithData(nullptr,buf.data(),buf.size(),nullptr);
    auto image=CGImageCreate(w,w,8,32,w*4,cs,kCGImageAlphaLast,provider,nullptr,false,kCGRenderingIntentDefault);
    auto url=CFURLCreateFromFileSystemRepresentation(nullptr,(const UInt8*)path,strlen(path),false);
    auto png=CGImageDestinationCreateWithURL(url,CFSTR("public.png"),1,nullptr);
    if(!image||!png){fprintf(stderr,"Unable to create %s\n",path);std::exit(1);}
    CGImageDestinationAddImage(png,image,nullptr);
    if(!CGImageDestinationFinalize(png)){fprintf(stderr,"Unable to write %s\n",path);std::exit(1);}
    CFRelease(png);CFRelease(url);CGImageRelease(image);CGDataProviderRelease(provider);CGColorSpaceRelease(cs);
}
}
int main(int argc,char** argv){
    if(argc!=5){fprintf(stderr,"usage: chime width samples_per_axis icon.png transparent.png\n");return 1;}
    int w=atoi(argv[1]),s=atoi(argv[2]);
    if(w<16 || w>4096 || s<1 || s>24)return 2;
    bell();pendant();
    build(0,int(faces.size()));
    fprintf(stderr,"%zu faces, %zu nodes, %d x %d px, %d samples/px\n",faces.size(),tree.size(),w,w,s*s);
    auto f=render(w,s);
    writePNG(argv[4],f,w);writePNG(argv[3],porcelain(f,w),w);
}
