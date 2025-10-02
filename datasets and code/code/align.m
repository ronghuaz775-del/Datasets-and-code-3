function B=align(A,b,per)
%A是某一个时间段下各特征对应的元胞矩阵，b是需要达到的目标长度
Per=A;
m=length(A);
for i=1:m %针对每一个特征
    lo=mean(Per{i}(:,4));%该内长度的均值
    the=atand(Per{i}(:,1));
    k_m=mean(the);%该周期段斜率均值
    for j=1:size(Per{i},1)%计算该时间段内所有粒的指标值
        In{i}(j)=myfun(Per{i}(j,:),lo,k_m);
    end
end

for i=1:m
    S(i)=sum(In{i});%记录周期内总体指标好的
end
for i=1:length(b)
    c(i)=S(b(i));
end
[c1,c2]=min(c);
aa=b(c2);%以该位置作为标准
e2=[];

for i=1:m
    PP{i}(1,1)=1;
    PP{i}(2,1)=Per{i}(1,4);
    for j=2:size(Per{i},1)
        PP{i}(1,j)=PP{i}(2,j-1)+1;
        PP{i}(2,j)=PP{i}(1,j)+Per{i}(j,4)-1;
    end
end%各周期内模糊信息粒的端点


%%统一模糊信息粒个数
for i=1:m
    if ~ismember(i, b)
        [C,D]=k_mean(Per{aa},Per{i});
        for j=1:length(C)
            if length(C{j})==1 %当第一个位置只有一个元素时，先看后面有没有跟他重复的，如果重复，去掉后面的
                for k=1:length(C)
                    if length(intersect(C{j},C{k}))>0%说明有交叉
                        ts(k)=1;
                    else
                        ts(k)=0;
                    end
                    ts(j)=0;%去除自己与自己有交叉的情况
                end
                if length(find(ts==1))~=0
                    ss=find(ts==1);
                    for k=1:length(ss)
                        if length(C{ss(k)})>1
                            C{ss(k)}(find(C{ss(k)}==C{j}))=[];
                        end
                    end
                end
            end

            if length(C{j})~=1 %如果该位置对应多个元素
                for k=1:length(C)
                    if k~=j
                        if length(intersect(C{j},C{k}))>0&&length(C{k})>1
                            se=intersect(C{j},C{k});
                            if D(j,se)<D(k,se)
                                C{k}(find(C{k}==se))=[];
                            else
                                C{j}(find(C{j}==se))=[];
                            end
                        end
                    end
                end
            end

            if length(C{j})==1
                for k=j+1:length(C)%找到后面类有共同元素
                    tf(k-j)=ismember(C{j},C{k});%%
                end
                e1=find(tf==1);%%
                % for g=1:length(e1)%判断这些类中是否含有多个元素
                %     e2=find(length(C{j+g})>1);
                % end
                % if length(e2)==0
                tff=[j j+1:j+length(e1)];
                if sum(Per{i}(j,:))~=0
                    if length(tff)>1
                        Per{i}=hebing(Per{i},tff,per{i}(PP{i}(1,tff(1)):PP{i}(2,tff(end))));
                    end
                end

            end
            tf=[];
            e1=[];
            ts=[];ss=[];tff=[];
        end

        for j=length(C):-1:1
            if length(C{j})>1
                Per{i}=fenge(Per{i},length(C{j}),Per{aa}(C{j},4),j);
            end
        end
        C(:)=[];labels=[];
    end
end

for i=1:m
    Per{i}(all(Per{i}==0,2),:)=[];
end
B=Per;