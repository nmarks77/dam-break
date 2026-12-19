#pragma once
#include "fluid.h"
struct Health {
    unsigned invalid=0, outside=0;
    float maxSpeed=0;
};
Health validateWater(const Fluid& f);
void spinWater(const Fluid& f,float centerX,float centerZ,int direction);
bool pickSurface(const unsigned char* volume,int R,float3 eye,float3 ray,float entry,float exit,float& x,float& z);
