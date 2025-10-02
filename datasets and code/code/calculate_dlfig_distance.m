function dist = calculate_dlfig_distance(Ab, Bb)
if Ab(4)==Bb(4)
    aa=dequal(Ab,Bb);
elseif Ab(4)~=Bb(4)
    if Ab(4)<Bb(4)
            A1=Bb;
            A1(4)=Ab(4);
            A2=[Bb(1),Bb(1)*Ab(4)+Bb(2),Bb(4)-Ab(4),Bb(3)];
            a=(Bb(1)*Bb(4)+Bb(2)-Ab(1)*Ab(4)-Ab(2))/(Bb(4)-Ab(4));
            A3=[a,Ab(1)*Ab(4)+Ab(2),Bb(4)-Ab(4),0];
            aa=0;
            aa=dequal(Ab,A1);
            aa=aa+dequal(A2,A3);
    elseif Ab(4)>Bb(4)
        A1=Ab;
            A1(4)=Bb(4);
            A2=[Ab(1),Ab(1)*Bb(4)+Ab(2),Ab(4)-Bb(4),Ab(3)];
            a=(Ab(1)*Ab(4)+Ab(2)-Bb(1)*Bb(4)-Bb(2))/(Ab(4)-Bb(4));
            A3=[a,Bb(1)*Bb(4)+Bb(2),Ab(4)-Bb(4),0];
            aa=0;
            aa=dequal(Bb,A1);
            aa=aa+dequal(A2,A3);
    end
end
dist=aa;
% k1 = g1(1); b1 = g1(2); sigma1 = g1(3); T1 = g1(4);
% k2 = g2(1); b2 = g2(2); sigma2 = g2(3); T2 = g2(4);
%
% delta_k = abs(k1 - k2);
% delta_sigma = abs(sigma1 - sigma2);
% T0 = min(T1, T2);
%
% main_dist = 0.5 * delta_k * T1 * T2 + ...
%             sqrt(2*pi)/2 * (delta_sigma * T0 + sigma1 * (T1-T0) + sigma2 * (T2-T0));
%
% alpha1 = (T1+T2) / (T1+T2+abs(b1)+abs(b2));
% alpha2 = (abs(b1)+abs(b2)) / (T1+T2+abs(b1)+abs(b2));
%
% modified_dist = alpha1 * abs(b1-b2) + alpha2 * abs(T1-T2);
%
% dist = main_dist + modified_dist;
end