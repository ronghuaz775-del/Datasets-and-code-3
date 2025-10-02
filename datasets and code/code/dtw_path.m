function [cost, path] = dtw_path(s, t)
    n=size(s,1); m=size(t,1);
    D=inf(n+1,m+1); D(1,1)=0;
    phi=zeros(n,m);
    for i=1:n
        for j=1:m
            d=calculate_dlfig_distance(s(i,:),t(j,:));
            [D(i+1,j+1),phi(i,j)] = min([D(i,j+1), D(i+1,j), D(i,j)] + d);
        end
    end
    cost=D(n+1,m+1);
    i=n; j=m; path=[];
    while i>0 && j>0
        path=[i,j;path];
        p=phi(i,j);
        if p==1, i=i-1;
        elseif p==2, j=j-1;
        else, i=i-1; j=j-1;
        end
    end
end