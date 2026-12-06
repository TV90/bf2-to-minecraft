#include <algorithm>
#include <cmath>
#include <cstdint>

// Cover the mesh surface on its dominant projection. Subpixel probes preserve thin diagonals.
#ifdef _WIN32
#define RASTER_EXPORT __declspec(dllexport)
#else
#define RASTER_EXPORT
#endif
extern "C" RASTER_EXPORT void paint(
    const float* vertices, const int* triangles, int count, int nx, int ny, int nz,
    const uint8_t* base, const uint8_t* detail, const uint8_t* dirt,
    const uint8_t* colorMap, int texsize, int alpha, int constant, int mode,
    uint8_t* blocks, uint8_t* weights)
{
    const int dims[]={nx,ny,nz}; const int mask=texsize-1;
    auto texel=[&](const uint8_t* tex,float u,float v) {
        return tex+4*(((int)std::floor(v*texsize)&mask)*texsize+((int)std::floor(u*texsize)&mask));
    };
    for(int face=0;face<count;face++){
        const float *p=vertices+9*triangles[3*face], *q=vertices+9*triangles[3*face+1], *r=vertices+9*triangles[3*face+2];
        float ab[3],ac[3],n[3];
        for(int i=0;i<3;i++){ab[i]=q[i]-p[i];ac[i]=r[i]-p[i];}
        for(int i=0;i<3;i++){int j=(i+1)%3,k=(i+2)%3;n[i]=ab[j]*ac[k]-ab[k]*ac[j];}
        int k=0;
        if(std::abs(n[1])>std::abs(n[k]))k=1;
        if(std::abs(n[2])>std::abs(n[k]))k=2;
        int a=(k+1)%3,b=(k+2)%3;
        float det=n[k]; if(std::abs(det)<1e-8f)continue;
        float inv=1.f/det;
        int amin=std::max(0,(int)std::floor(std::min({p[a],q[a],r[a]})));
        int amax=std::min(dims[a]-1,(int)std::floor(std::max({p[a],q[a],r[a]})));
        int bmin=std::max(0,(int)std::floor(std::min({p[b],q[b],r[b]})));
        int bmax=std::min(dims[b]-1,(int)std::floor(std::max({p[b],q[b],r[b]})));
        auto write=[&](int x,int y,float s,float t,int score){
            float uv[6];for(int i=0;i<6;i++)uv[i]=p[3+i]+s*(q[3+i]-p[3+i])+t*(r[3+i]-p[3+i]);
            const uint8_t* bs=texel(base,uv[0],uv[1]);
            const uint8_t* de=texel(detail,uv[2],uv[3]);
            const uint8_t* di=texel(dirt,uv[4],uv[5]);
            if((alpha==1 && bs[3]<105) || (alpha==2 && de[3]<105))return;
            int point[3];point[a]=x;point[b]=y;point[k]=(int)std::floor(p[k]+s*ab[k]+t*ac[k]);
            if(point[k]<0||point[k]>=dims[k])return;
            int index=(point[1]*nz+point[2])*nx+point[0];
            if(weights[index]>=score)return;
            int block=constant;
            if(block==0){
                int rgb[3];
                for(int c=0;c<3;c++){
                    float color=bs[c]*de[c]/255.f*(.72f+.28f*di[c]/255.f);
                    rgb[c]=std::min(31,(int)(color/8.f));
                }
                // The lookup tables distinguish walls from roofs and discrete glass/metal bands.
                block=colorMap[((k==1?1:0)*32768)+(rgb[0]*32+rgb[1])*32+rgb[2]];
            }
            blocks[index]=(uint8_t)block;weights[index]=(uint8_t)score;
        };
        if(amin>amax||bmin>bmax)continue;
        for(int j=bmin;j<=bmax;j++)for(int i=amin;i<=amax;i++){
            // A centre sample wins over a shared edge. Mesh slivers can still claim a previously empty cell.
            const float probes[][2]={{.5f,.5f},{.19f,.19f},{.81f,.19f},{.19f,.81f},{.81f,.81f}};
            for(int h=0;h<5;h++){
                float da=i+probes[h][0]-p[a],db=j+probes[h][1]-p[b];
                float s=(da*ac[b]-db*ac[a])*inv,t=(ab[a]*db-ab[b]*da)*inv;
                if(s>=-.00002f && t>=-.00002f && s+t<=1.00002f)
                    write(i,j,s,t,(h==0?88:47)+(k==1?2:0)+mode);
            }
        }
        // Pieces thinner than a sample (railings, cablework, window frames) must still join end to end.
        if(std::abs(det)<3.f){
            int steps=(int)std::ceil(std::max({std::abs(ab[a]),std::abs(ab[b]),std::abs(ac[a]),std::abs(ac[b])})*2);
            steps=std::max(1,steps);
            for(int i=0;i<=steps;i++){
                float u=(i+.5f)/(steps+1),s=u*.92f,t=(1.f-u)*.5f;
                int x=(int)std::floor(p[a]+s*ab[a]+t*ac[a]),y=(int)std::floor(p[b]+s*ab[b]+t*ac[b]);
                if(x>=amin&&x<=amax&&y>=bmin&&y<=bmax)write(x,y,s,t,25+mode);
            }
        }
    }
}
