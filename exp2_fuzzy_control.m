function exp2_fuzzy_control
% 统一论域和对称规则，Mamdani 乘积蕴含、求和聚合、重心法
out=fileparts(mfilename('fullpath')); Ts=.001; t=(0:23999)*Ts;
r=(-1).^floor((0:numel(t)-1)/6000);
[A,B,C,~]=ssdata(c2d(tf(4,[1 2 5 0]),Ts));
fis=mamfis('Name','fuzzy_ctrl','AndMethod','prod','ImplicationMethod','prod','AggregationMethod','sum','DefuzzificationMethod','centroid');
names={'E','EC','U'}; lang={'NB','NM','NS','ZO','PS','PM','PB'};
for j=1:3
    if j<3, fis=addInput(fis,[-3 3],'Name',names{j});else,fis=addOutput(fis,[-3 3],'Name','U');end
    for i=1:7
        fis=addMF(fis,names{j},'trimf',i-4+[-1 0 1],'Name',lang{i});
    end
end
[I,J]=ndgrid(1:7);R=max(1,min(7,I+J-4));
fis=addRule(fis,[I(:) J(:) R(:) ones(49,2)]);
% 输出三角形在 [-3,3] 内的面积和一阶矩。乘积蕴含与求和聚合可按规则分别累加。
gridU=linspace(-3,3,601);
mu=max(0,1-abs(gridU-(-3:3)'));
mass=sum(mu,2);moment=mu*gridU';
% 与 MATLAB 原生推理核对
op=evalfisOptions('NumSamplePoints',601);
[E,EC]=ndgrid(-3:.15:3);ref=evalfis(fis,[E(:) EC(:)],op);
V=arrayfun(@(x,y)infer(x,y,R,mass,moment),E,EC);
fprintf('推理最大差值 %.8g\n',max(abs(ref-V(:))));
assert(max(abs(ref-V(:)))<1e-6)
rng(0);d=.02*(2*rand(size(t))-1);
% 每行依次为 PID 的 Kp Ki Kd、微分滤波系数以及模糊控制的 Ke Kec Ku
cfg=[.84 .001 .096 13 .52 .059 1.65; .66 .001 .195 9 .45 .13 1.5];
Y=zeros(4,numel(t)); metrics=zeros(4,4);
for h=1:4
    j=1+(h>2);p=cfg(j,:);nd=500*(j-1);buf=zeros(1,numel(t)+nd);
    x=zeros(3,1);prev=0;v=0;ie=0;
    for k=1:numel(t)
        y=C*x+(j-1)*d(k);e=r(k)-y;
        v=(v+p(4)*(e-prev))/(1+p(4)*Ts);prev=e;
        if mod(h,2)
            ie=ie+Ts*e; u=p(1)*e+p(2)*ie+p(3)*v;
        else
            u=p(7)*infer(p(5)*e,p(6)*v,R,mass,moment);
        end
        buf(k+nd)=u; x=A*x+B*buf(k);Y(h,k)=y;
    end
    % 四个平段分别相对跳变量计算超调，调节带为目标值上下 0.05
    er=reshape(r-Y(h,:),6000,4);direct=er.*[1 -1 1 -1];ts=zeros(1,4);
    for m=1:4
        idx=find(abs(er(:,m))>.05,1,'last');if ~isempty(idx),ts(m)=idx*Ts;end
        if ts(m)>=6,ts(m)=Inf;end
    end
    metrics(h,:)=[max(max(0,-min(direct))./[1 2 2 2])*100 max(ts) mean(abs(er(end-499:end,:)),'all') mean(abs(er),'all')];
    fprintf('方案 %d 指标 %.6f %.6f %.6f %.6f 末值 %.5f %.5f %.5f %.5f\n',h,metrics(h,:),Y(h,6000:6000:end))
end
save(fullfile(out,'exp2_results.mat'),'metrics','Y','cfg','t','r','d','R')
for n=1:9
    height=315;if n==5,height=480;elseif n==9,height=430;elseif n==3,height=350;end
    figure('Visible','off','Color','w','Position',[50 50 760 height]);
    if n<=2||n==4
        plot(t,r,'k--','LineWidth',1.1); hold on
        if n~=2,plot(t,Y(1,:),'b','LineWidth',1.45);end
        if n~=1,plot(t,Y(2,:),'r','LineWidth',1.2);end
        if n==1,legend('参考输入','PID');elseif n==2,legend('参考输入','模糊控制');else,legend('参考输入','PID','模糊控制');end
        axesT
    elseif n==3
        plotfis(fis);
    elseif n==5
        for m=1:2
            subplot(2,1,m);plot(t,r,'k--',t,Y(2+m,:),'LineWidth',1.05);axesT
            if m==1,legend('参考输入','重调 PID');else,legend('参考输入','重调模糊控制');end
        end
    elseif n<=8
        plot(gridU,mu,'LineWidth',1.6);xlabel(names{n-5});ylabel('隶属度');legend(lang,'Location','eastoutside');xlim([-3 3]);grid on
    else
        surf(E,EC,V,'EdgeColor','none');xlabel('E');ylabel('EC');zlabel('U');colorbar;view(135,25)
    end
    print(gcf,fullfile(out,sprintf('L2_%d.png',n)),'-dpng','-r155');close(gcf)
end
end
function axesT
grid on;axis([0 24 -1.4 1.4]);xlabel('时间 / s');ylabel('输入与输出');legend('Location','eastoutside')
end
function u=infer(x,y,R,mass,moment)
a=max(0,1-abs(min(3,max(-3,x))-(-3:3)'));b=max(0,1-abs(min(3,max(-3,y))-(-3:3)));
w=a*b;u=sum(w.*moment(R),'all')/sum(w.*mass(R),'all');
end
