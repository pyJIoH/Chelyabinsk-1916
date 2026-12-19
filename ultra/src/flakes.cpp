// Projected, defocused snow with an anisotropic kernel along its velocity vector.
// Coordinates in final frame pixels. Linear superposition of light at this optical depth.
#include <cmath>
#include <algorithm>
#include <cstdint>
extern "C" void drizzle(uint8_t* im, int width, int height, float* pts, int n){
 for(int k=0;k<n;++k){
  float* p=pts+7*k;
  float x=p[0],y=p[1],dx=p[2],dy=p[3],rx=p[4],ry=p[5],alpha=p[6];
  float v=std::sqrt(dx*dx+dy*dy)+.00001f;
  float ca=dx/v,sa=dy/v;
  int sz=std::ceil(2.31f*rx);
  float ix=.5f/(rx*rx),iy=.5f/(ry*ry);
  float aa=ca*ca*ix+sa*sa*iy,bb=2*ca*sa*(ix-iy),cc=sa*sa*ix+ca*ca*iy;
  int l=std::max(0,int(x)-sz),r=std::min(width-1,int(x)+sz);
  for(int j=std::max(0,int(y)-sz);j<=std::min(height-1,int(y)+sz);++j){
   uint8_t* ptr=im+3*(j*width+l);
   float w=j-y,of=cc*w*w,bd=bb*w;
   for(int i=l;i<=r;i++,ptr+=3){
    float h=i-x;
    float a=of+h*(aa*h+bd);
    if(a>5.1f)continue;
    float t=alpha*std::exp(-a);
    ptr[0]=uint8_t(.5f+ptr[0]+(250-ptr[0])*t);
    ptr[1]=uint8_t(.5f+ptr[1]+(239-ptr[1])*t);
    ptr[2]=uint8_t(.5f+ptr[2]+(230-ptr[2])*t);
   }
  }
 }
}
