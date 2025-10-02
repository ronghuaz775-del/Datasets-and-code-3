function Da=dequal(Aa,Ba) %A,B为等长模糊信息粒
%%首先计算模糊信息粒的距离，后基于DTW的思想计算多线性模糊信息粒的距离
k=abs(Aa(1)-Ba(1));b=abs(Aa(2)-Ba(2));delta=abs(Aa(4)-Ba(4));
tolerance = 1e-10;
if Aa(1)-Ba(1)<tolerance&&Aa(2)-Ba(2)<tolerance&&Aa(3)-Ba(3)<tolerance
    Da=0;
else
    t=(Aa(2)-Ba(2))/(Aa(1)-Ba(1));
    if t<0
        Da=0.5*k*(Aa(3)^2)+(b+sqrt(2*pi)*0.5*delta)*Aa(3);
    elseif t>=0&&t<Aa(3)
        Da=-k*t^2+2*b*t+(-b+0.5*Aa(3)*k+sqrt(2*pi)*0.5*delta)*Aa(3);
    elseif t>Aa(3)
        Da=-0.5*k*(Aa(3)^2)+(b+sqrt(2*pi)*0.5*delta)*Aa(3);
    end
end