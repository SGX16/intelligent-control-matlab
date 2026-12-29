%% 实验报告3：神经网络辨识与自适应控制
% 题1：BP神经网络辨识非线性对象 + 最小二乘ARX对比 + 泛化检验 + 隐层节点研究
% 题2：单神经元模型参考自适应控制（MRAC）——五组仿真实验
% BP网络为手工实现（梯度下降），不依赖任何工具箱
function exp3_neural
out=fileparts(mfilename('fullpath'));rng(1);

%% ==================== 题1：BP神经网络辨识 ====================
fprintf('================== 题1 BP辨识 vs 最小二乘 ==================\n');

% --- (1) 产生500组随机激励，采集训练数据 ---
% 对象: y(k+1) = [0.6y(k)+0.3y(k-1)]/[1+y(k-1)^2] + sin(u(k)) + 0.2*u(k)*y(k)
N1 = 502;
u_tr = [0 1.5*(2*rand(1,500)-1) 0];          % 幅值[-1.5,1.5]均匀随机
y_tr = zeros(1,N1);
y_tr(2) = sin(u_tr(1));
for k = 2:N1-1
    y_tr(k+1) = (0.6*y_tr(k)+0.3*y_tr(k-1))/(1+y_tr(k-1)^2) ...
                + sin(u_tr(k)) + 0.2*u_tr(k)*y_tr(k);
end
% 样本 phi(k)=[y(k),y(k-1),u(k)]^T -> 目标 y(k+1)
M = N1-2;
X = zeros(M,3); Yt = zeros(M,1);
for k = 2:N1-1
    X(k-1,:) = [y_tr(k), y_tr(k-1), u_tr(k)];
    Yt(k-1)  = y_tr(k+1);
end
fprintf('训练样本 %d 组\n', M);

% --- (2) 手工BP网络 3-N-1（隐层tanh，输出线性，逐样本梯度下降）---
nh = 10;                               % 隐层节点数
xm = mean(X);                          % 1x3
xs = std(X); xs(xs==0)=1;              % 1x3
Xn  = (X-xm)./xs;                      % Mx3 归一化
ymean = mean(Yt); ystd = std(Yt);      % 标量
Yn  = (Yt-ymean)/ystd;                 % Mx1
% 权值：W1(nh x 3), b1(nh x 1), W2(nh x 1), b2(标量)
W1 = 0.5*randn(nh,3); b1 = zeros(nh,1);
W2 = 0.5*randn(nh,1); b2 = 0;
lr = 0.02; epochs = 600;
mse_hist = zeros(1, epochs);
for ep = 1:epochs
    idx = randperm(M);                 % 1xM 行向量
    for ii = 1:M
        i = idx(ii);                   % 单个标量索引
        x = Xn(i,:).';                 % 3x1 列向量（用 .' 避免共轭）
        t = Yn(i);                     % 标量
        h  = tanh(W1*x + b1);          % nhx1
        o  = W2.'*h + b2;              % 1x1 标量
        e  = o - t;                    % 标量
        dW2 = e*h;                     % nhx1
        db2 = e;                       % 标量
        dh  = (1-h.^2).*(e*W2);        % nhx1  (e标量 * W2列向量)
        dW1 = dh*x.';                  % nhx3  (nhx1 * 1x3)
        db1 = dh;                      % nhx1
        W2 = W2 - lr*dW2;              % nhx1
        b2 = b2 - lr*db2;              % 标量
        W1 = W1 - lr*dW1;              % nhx3
        b1 = b1 - lr*db1;              % nhx1
    end
    H_all = tanh(Xn*W1.' + b1.');      % Mxnh
    pred  = H_all*W2 + b2;             % Mx1
    mse_hist(ep) = mean((pred - Yn).^2);
end
fprintf('BP训练完成，最终MSE(归一化)=%.6f\n', mse_hist(end));

panel(325);
plot(1:epochs, mse_hist, 'b'); grid on;
xlabel('Epoch'); ylabel('归一化MSE'); title('BP网络训练误差收敛曲线');

% --- (3) 最小二乘ARX: y(k+1)=a1*y(k)+a2*y(k-1)+b1*u(k) ---
theta = X \ Yt;                        % 批处理最小二乘 [a1 a2 b1]
fprintf('LS估计: a1=%.4f  a2=%.4f  b1=%.4f\n', theta(1), theta(2), theta(3));
% 递推最小二乘（RLS）参数收敛过程（报告要求图）
P = 10*eye(3); th_r = zeros(3,M); th = zeros(3,1); lam = 1;
for k = 1:M
    phi = X(k,:)';
    Kg  = P*phi/(lam + phi'*P*phi);
    th  = th + Kg*(Yt(k) - phi'*th);
    P   = (P - Kg*(phi'*P))/lam;
    th_r(:,k) = th;
end
fprintf('RLS最终参数: a1=%.4f a2=%.4f b1=%.4f\n', th(1), th(2), th(3));
finish(out,1);panel(325);
plot(th_r'); grid on; legend('a_1','a_2','b_1');
xlabel('递推步数'); title('递推最小二乘参数收敛过程');

% --- (4) 泛化检验：双频扫频正弦 200组 ---
Nv = 202;
kv = 0:Nv-1;
u_val = 1.5*sin(2*pi*kv/50) + 0.5*sin(2*pi*kv/10);
y_val = zeros(1,Nv);
y_val(2) = sin(u_val(1));
for k = 2:Nv-1
    y_val(k+1) = (0.6*y_val(k)+0.3*y_val(k-1))/(1+y_val(k-1)^2) ...
                 + sin(u_val(k)) + 0.2*u_val(k)*y_val(k);
end
Mv = Nv-2;
Xv = zeros(Mv,3); Yv = zeros(Mv,1);
for k = 2:Nv-1
    Xv(k-1,:) = [y_val(k), y_val(k-1), u_val(k)];
    Yv(k-1)   = y_val(k+1);
end
% BP预测
Xvn = (Xv-xm)./xs;                     % Mvx3
y_nn = (tanh(Xvn*W1.' + b1.')*W2 + b2)*ystd + ymean;  % Mvx1
% LS预测
y_ls = Xv*theta;                        % Mvx1
rmse_nn = sqrt(mean((y_nn-Yv).^2));
rmse_ls = sqrt(mean((y_ls-Yv).^2));
fprintf('验证集RMSE: BP网络=%.4f   最小二乘线性=%.4f\n', rmse_nn, rmse_ls);
finish(out,2);panel(325);
plot(Yv,'k','LineWidth',1); hold on;
plot(y_nn,'r','LineWidth',1); plot(y_ls,'b--','LineWidth',1); grid on;
legend('真实输出','神经网络输出','最小二乘线性模型','Location','eastoutside');
title(sprintf('验证集输出对比 (RMSE: BP=%.3f, LS=%.3f)', rmse_nn, rmse_ls));
xlabel('样本序号');

% --- (5) 隐层节点数参数研究 3/5/10 ---

finish(out,3);
% 统一学习轮数及梯度计算方式，10 节点直接复用主网络
hs=[3 5 10]; rmses=[0 0 rmse_nn];
for hi=1:2
    nhh=hs(hi); W=0.5*randn(nhh,3);v=0.5*randn(nhh,1); b=zeros(nhh,1);c=0;
    for ep=1:epochs
        for i=randperm(M)
            xx=Xn(i,:)'; h=tanh(W*xx+b); e=v'*h+c-Yn(i); dh=(1-h.^2).*(v*e);
            v=v-lr*e*h; c=c-lr*e; W=W-lr*dh*xx'; b=b-lr*dh;
        end
    end
    yh=(tanh(Xvn*W'+b')*v+c)*ystd+ymean;
    rmses(hi)=sqrt(mean((yh-Yv).^2));
end
disp('3 5 10 个节点验证误差、LS训练误差');disp([rmses sqrt(mean((Yt-X*theta).^2))])
panel(300);bar(1:3,rmses,.5);xticks(1:3);xticklabels({'3','5','10'});ylim([0 max(rmses)*1.3])
text(1:3,rmses,compose('%.4f',rmses),'HorizontalAlignment','center','VerticalAlignment','bottom')
xlabel('隐层节点数');ylabel('验证 RMSE');grid on;finish(out,4)
% 模型参考自适应控制
panel(410);axis off
box=@(p,s)annotation('textbox',p,'String',s,'Interpreter','tex','HorizontalAlignment','center','VerticalAlignment','middle','FontSize',12,'LineWidth',1.2);
arr=@(x,y)annotation('arrow',x,y,'HeadLength',7,'HeadWidth',7);
ln=@(x,y)annotation('line',x,y);
note=@(p,s)annotation('textbox',p,'String',s,'LineStyle','none','HorizontalAlignment','center','VerticalAlignment','middle','FontSize',11);
box([.16 .76 .28 .16],{'参考模型','G_m(s) = 2 / (s + 2)'});
box([.14 .43 .31 .16],{'单神经元控制器','u = w_1 r + w_2 y + w_3 v'});
box([.54 .43 .26 .16],{'二阶对象','G(s) = 1 / (s^2 + 1.5s + 1)'});
box([.41 .045 .36 .15],{'学习机构','w_i(k+1) = w_i(k) - \eta_i e(k)x_i(k)'});
box([.69 .78 .12 .12],'y - y_m');
arr([.05 .14],[.51 .51]);note([.01 .52 .08 .07],'r');
ln([.09 .09],[.51 .84]);arr([.09 .16],[.84 .84]);arr([.44 .69],[.84 .84]);note([.5 .85 .11 .08],'y_m');
arr([.45 .54],[.51 .51]);note([.446 .52 .05 .07],'u');arr([.8 .96],[.51 .51]);note([.9 .52 .08 .07],'y');
ln([.87 .87],[.51 .84]);arr([.87 .81],[.84 .84]);ln([.75 .75],[.78 .68]);ln([.75 .5],[.68 .68]);arr([.5 .5],[.68 .195]);note([.49 .68 .12 .08],'e');
ln([.87 .87],[.51 .30]);ln([.87 .34],[.30 .30]);arr([.34 .34],[.30 .43]);note([.55 .30 .30 .09],'y, v = dy/dt');
arr([.67 .67],[.3 .195]);ln([.09 .09],[.51 .12]);arr([.09 .41],[.12 .12]);note([.09 .13 .08 .07],'r');
ln([.41 .22],[.17 .17]);arr([.22 .22],[.17 .43]);note([.11 .225 .1 .09],'w_i');
finish(out,5)
eta=[.5;.1;.05];w0=.1*ones(3,1); t=(0:5999)*.01;
D=runCase(eta,w0,false,false);B=runCase(eta,zeros(3,1),false,false);
for Q={D,B}
    Z=Q{1};format long g;disp('末值w,末5s MAE,全程MAE,误差峰值,初段和其后控制峰值,速度峰值')
    disp([Z(5:7,end)' mean(abs(Z(3,end-499:end))) mean(abs(Z(3,:))) max(abs(Z(3,:))) max(abs(Z(4,1:1000))) max(abs(Z(4,1001:end))) max(abs(Z(8,:)))])
end
panel(455);subplot(2,1,1);tracks(t,D);subplot(2,1,2);tracks(t(1:301),D(:,1:301));finish(out,6)
for n=7:9
    panel(280)
    if n==7,plot(t,D(3,:));axisT('跟踪误差 e');
    elseif n==8,weights(t,D);
    else,plot(t,D(4,:));axisT('控制量 u');end
    finish(out,n);
end
panel(570);
levels=[.05 .2 .8 1 1.5 2 3 4 5 8 10];
for j=1:length(levels)
    a=levels(j);Z=runCase(a*ones(3,1),w0,false,false);
    fprintf('eta %.2f 有效时长 %.2fs 末段 MAE %.6f 全程 MAE %.6f 峰值 %.4f\n',a,sum(isfinite(Z(1,:)))*.01,mean(abs(Z(3,end-499:end))),mean(abs(Z(3,:))),max(abs(Z(3,:))))
    if j==2,U=Z;end
    if j<=3
        subplot(3,2,2*j-1);plot(t,Z(3,:));axisT('误差');title(sprintf('η = %.2f',a));
        subplot(3,2,2*j);weights(t,Z);
    end
end
finish(out,10)
panel(540);subplot(3,1,1);plot(t,abs(U(3,:)),t,abs(D(3,:)));axisT('|e|');legend('统一 0.2','分通道')
subplot(3,1,2);weights(t,U);ylabel('统一学习率');subplot(3,1,3);weights(t,D);ylabel('分通道');finish(out,11)
Z=runCase(eta,w0,true,false);fprintf('两输入停止时刻 %.2f\n',sum(isfinite(Z(1,:)))*.01)
panel(470);subplot(2,1,1);plot(t,D(2,:),'k--',t,D(1,:),t,Z(1,:));ylim([-10 10]);axisT('输出');legend('参考','三输入','两输入','Location','eastoutside')
subplot(2,1,2);plot(t,D(3,:),t,Z(3,:));ylim([-10 10]);axisT('误差');legend('三输入','两输入','Location','eastoutside');finish(out,12)
P=runCase(eta,w0,false,true);panel(490);subplot(2,1,1);tracks(t,P);xline(30,':','阻尼切换','HandleVisibility','off')
subplot(2,1,2);weights(t,P);xline(30,':','HandleVisibility','off');finish(out,13)
disp('阻尼切换前后权值、同一时段误差峰值及末5秒 MAE');disp([P(5:7,3000)' P(5:7,end)' max(abs(P(3,3001:4000))) max(abs(D(3,3001:4000))) mean(abs(P(3,end-499:end)))])
format short;save(fullfile(out,'exp3_results.mat'),'D','U','B','Z','P','t','rmses','theta','rmse_ls','rmse_nn')
end
function D=runCase(eta,w,two,change)
% 各列分别记录 k 时刻的输出、参考输出、误差、控制量、三路权值、速度估计
Ts=.01;mat=@(b)expm([0 1 0;-1 -b 1;0 0 0]*Ts);
A=mat(1.5);ym=0;x=[0;0];prev=0;D=nan(8,6000);if two,w(3)=0;end
for k=1:6000
    if change && k==3001,A=mat(2.5);end
    r=(-1)^floor((k-1)/1000); y=x(1); v=(y-prev)/Ts; e=y-ym;
    if ~isfinite(y)||abs(y)>10,break;end
    xx=[r;y;v]; if two,xx(3)=0;end
    u=w'*xx; D(:,k)=[y;ym;e;u;w;v];
    x=A(1:2,:)*[x;u];ym=exp(-2*Ts)*ym+(1-exp(-2*Ts))*r;
    w=w-eta.*(e*xx);prev=y;
end
end
function panel(h)
figure('Color','w','Visible','off','Position',[70 60 780 h]);
end
function finish(out,k)
print(gcf,fullfile(out,sprintf('L3_%d.png',k)),'-dpng','-r165');close(gcf)
end
function axisT(s)
grid on;xlabel('时间 / s');ylabel(s);
end
function tracks(t,Z)
plot(t,Z(2,:),'k--',t,Z(1,:),'r','LineWidth',1.1);legend('参考模型','对象输出','Location','eastoutside');axisT('输出')
end
function weights(t,Z)
plot(t,Z(5:7,:),'LineWidth',1.15);legend('w_1','w_2','w_3','Location','eastoutside');axisT('权值')
end
