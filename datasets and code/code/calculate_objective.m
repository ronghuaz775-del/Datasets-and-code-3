function obj = calculate_objective(data, prototypes, U, m)
    N=length(data); c=length(prototypes); obj=0;
    for j=1:N
        for i=1:c
            d = calculate_dtw_distance(data{j},prototypes{i});
            obj = obj + (U(j,i)^m) * (d^2);
        end
    end
end