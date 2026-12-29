%% 实验四 遗传算法仿真
% 实验一：遗传算法优化 PID 控制器参数（ITAE 最小）
% 实验二：遗传算法优化模糊控制规则表
% 运行环境：MATLAB R2023b（采用自编模糊推理）
function exp4_genetic
% 运行后保存两种优化结果和四张图

outDir = fileparts(mfilename('fullpath'));  % 图片与结果保存在脚本所在目录
if isempty(outDir), outDir = pwd; end

%% ---------------- 公共参数 ----------------
Ts = 0.01; T = 5; Nn = round(T/Ts); t = (1:Nn)'*Ts;
Gp = tf(4,[1 2 4]);                        % wn = 2 rad/s, zeta = 0.5
Gd = c2d(Gp,Ts); [bd,ad] = tfdata(Gd,'v');
bd = [zeros(1,3-numel(bd)), bd];
fprintf('离散对象: b=[%.6g %.6g %.6g], a=[%.6g %.6g %.6g]\n', bd, ad);

%% ================= 实验一：GA 优化 PID =================
range = [0 20; 0 2; 0 5];                  % Kp、Ki、Kd 搜索范围
L = 10; N = 40; G = 50; pc = 0.8; pm = 0.02;
seeds = [1 2 3];
Kbest = zeros(3,3); Jbest = zeros(3,1);
histBest = zeros(G,3); histMean = zeros(G,3);

for s = 1:3
    rng(seeds(s));
    pop = randi([0 1],N,3*L);
    J = eval_pop_pid(pop,range,L,Ts,Nn,t,bd,ad);
    F = 1./(J+0.001);
    bestJ = inf; bestCh = pop(1,:); bestF = -inf;
    for gen = 1:G
        histBest(gen,s) = max(F); histMean(gen,s) = mean(F);
        [~,im] = max(F);
        if J(im) < bestJ
            bestJ = J(im); bestCh = pop(im,:); bestF = F(im);
        end
        % 轮盘赌选择
        cumF = cumsum(F)/sum(F);
        idx = zeros(1,N);
        for i = 1:N
            idx(i) = find(cumF >= rand, 1);
        end
        newpop = pop(idx,:);
        % 单点交叉
        for i = 1:2:N-1
            if rand < pc
                cut = randi([1 3*L-1]);
                newpop([i i+1],cut+1:end) = newpop([i+1 i],cut+1:end);
            end
        end
        % 单点变异
        for row=1:N
            if rand<pm
                pos=randi(3*L); newpop(row,pos)=1-newpop(row,pos);
            end
        end
        % 精英保留：当代最优替换子代最差
        Jn = eval_pop_pid(newpop,range,L,Ts,Nn,t,bd,ad);
        Fn = 1./(Jn+0.001);
        [~,iw] = min(Fn);
        newpop(iw,:) = bestCh; Fn(iw) = bestF; Jn(iw) = bestJ;
        pop = newpop; J = Jn; F = Fn;
    end
    [Kbest(s,1), Kbest(s,2), Kbest(s,3)] = decode_pid(bestCh,range,L);
    Jbest(s) = bestJ;
    fprintf('种子 %d: Kp=%.3f Ki=%.3f Kd=%.3f, ITAE=%.4f, 最优适应度=%.4f\n', ...
        seeds(s), Kbest(s,1), Kbest(s,2), Kbest(s,3), Jbest(s), bestF);
end

% 取三次运行中 ITAE 最小的一组作最优参数
[~,sb] = min(Jbest);
Kopt = Kbest(sb,:);
% 对比仿真延长到 10 s：闭环慢极点使调节时间超过 5 s，ITAE 仍按前 5 s 统计
Tcmp = 10; Ncmp = round(Tcmp/Ts); tcmp = (0:Ncmp-1)'*Ts;
[e_opt,y_opt] = sim_pid(Kopt(1),Kopt(2),Kopt(3),Ts,Ncmp,bd,ad);
[e_exp,y_exp] = sim_pid(10,2,1,Ts,Ncmp,bd,ad);
[Mopt, ts_opt, ts5_opt] = perf(y_opt,tcmp,Ts);
[Mexp, ts_exp, ts5_exp] = perf(y_exp,tcmp,Ts);
Jopt = sum(t.*abs(e_opt(1:Nn)))*Ts;
Jexp = sum(t.*abs(e_exp(1:Nn)))*Ts;

figure('Visible','off','Color','w','Position',[100 100 720 420]);
plot(1:G,histBest(:,1),'r-','LineWidth',1.5); hold on;
plot(1:G,histMean(:,1),'b--','LineWidth',1.2);
xlabel('迭代代数'); ylabel('适应度 F'); grid on;
legend('每代最优适应度','每代平均适应度','Location','southeast');
title(sprintf('实验一 GA 适应度收敛曲线（种子 %d）',seeds(1)));
print(gcf,fullfile(outDir,'fig1_PID适应度收敛.png'),'-dpng','-r200'); close(gcf);

figure('Visible','off','Color','w','Position',[100 100 720 420]);
plot(tcmp,y_opt,'r-','LineWidth',1.5); hold on;
plot(tcmp,y_exp,'b--','LineWidth',1.2);
plot(tcmp,ones(size(tcmp)),'k:','LineWidth',1);
xlabel('时间 t/s'); ylabel('输出 y'); grid on;
legend(sprintf('GA 最优 (Kp=%.2f, Ki=%.2f, Kd=%.2f)',Kopt), ...
       '经验参数 (10, 2, 1)','参考输入','Location','southeast');
title('实验一 阶跃响应对比');
print(gcf,fullfile(outDir,'fig2_PID阶跃响应对比.png'),'-dpng','-r200'); close(gcf);

fprintf('\n=== 实验一 性能对比 ===\n');
fprintf('GA 最优: Kp=%.3f Ki=%.3f Kd=%.3f | σ=%.2f%% ts2=%.3fs ts5=%.3fs ITAE=%.4f\n', ...
    Kopt(1),Kopt(2),Kopt(3),Mopt,ts_opt,ts5_opt,Jopt);
fprintf('经验参数: Kp=10.000 Ki=2.000 Kd=1.000 | σ=%.2f%% ts2=%.3fs ts5=%.3fs ITAE=%.4f\n', ...
    Mexp,ts_exp,ts5_exp,Jexp);

%% ================= 实验二：GA 优化模糊规则 =================
expRules = [0 0 0 1 2;
            0 0 1 2 3;
            0 1 2 3 4;
            1 2 3 4 4;
            2 3 4 4 4];                    % 标准 5 档对称规则表（行=E，列=EC）
Ke = 3; Kec = 30; Ku = 1;                  % EC 按差分计算，Kec 取 30（等效量化）
[muE,muEC,MU,uG] = fuzzy_basis(51,41);
nG = size(muE,1);

N = 40; G = 50; pc = 0.8; pm = 0.05;
rng(4);
pop = zeros(N,25);
expVec = reshape(expRules.',1,25);
for i = 1:N
    if i <= N/2                            % 一半：经验规则+随机扰动
        v = expVec; nm = randi([1 5]);
        pos = randperm(25,nm);
        for p = pos, v(p) = mod(v(p)+randi(4),5); end
        pop(i,:) = v;
    else                                   % 一半：完全随机
        pop(i,:) = randi([0 4],1,25);
    end
end
Jv = eval_pop_fuzzy(pop,Ke,Kec,Ku,Ts,Nn,bd,ad,muE,muEC,MU,uG,nG);
F = 1./(Jv+0.001);
bestJ = inf; bestCh = expVec; bestF = -inf; Jh = zeros(1,G); Fmean=zeros(1,G);
for gen = 1:G
    Jh(gen) = min(Jv); Fmean(gen)=mean(F);
    [jm,im] = min(Jv);
    if jm < bestJ
        bestJ = jm; bestCh = pop(im,:); bestF = F(im);
    end
    % 轮盘赌
    cumF = cumsum(F)/sum(F);
    idx = zeros(1,N);
    for i = 1:N
        idx(i) = find(cumF >= rand, 1);
    end
    newpop = pop(idx,:);
    % 单点交叉（交叉点在第 1~24 个基因之间）
    for i = 1:2:N-1
        if rand < pc
            cut = randi([1 24]);
            newpop([i i+1],cut+1:end) = newpop([i+1 i],cut+1:end);
        end
    end
    % 变异：随机选一个基因改为 0~4 中另一合法取值
    for i = 1:N
        if rand < pm
            g = randi(25);
            cand = setdiff(0:4, newpop(i,g));
            newpop(i,g) = cand(randi(numel(cand)));
        end
    end
    % 精英保留
    Jn = eval_pop_fuzzy(newpop,Ke,Kec,Ku,Ts,Nn,bd,ad,muE,muEC,MU,uG,nG);
    Fn = 1./(Jn+0.001);
    [~,iw] = min(Fn);
    newpop(iw,:) = bestCh; Fn(iw) = bestF; Jn(iw) = bestJ;
    pop = newpop; Jv = Jn; F = Fn;
end

bestRules = reshape(bestCh,5,5).';
[Jfexp, y_fexp] = sim_fuzzy(expVec,Ke,Kec,Ku,Ts,Ncmp,Nn,bd,ad,muE,muEC,MU,uG,nG);
[Jfopt, y_fopt] = sim_fuzzy(bestCh,Ke,Kec,Ku,Ts,Ncmp,Nn,bd,ad,muE,muEC,MU,uG,nG);
[Mfexp, tsf_exp, tsf5_exp] = perf(y_fexp,tcmp,Ts);
[Mfopt, tsf_opt, tsf5_opt] = perf(y_fopt,tcmp,Ts);
figure('Visible','off','Color','w','Position',[100 100 720 420]);
plot(1:G,1./(Jh+0.001),'r-','LineWidth',1.5);hold on;plot(1:G,Fmean,'b--','LineWidth',1.2); grid on;
legend('最优适应度','平均适应度','Location','southeast');
xlabel('迭代代数'); ylabel('适应度 F'); 
title('实验二 GA 优化模糊规则的收敛曲线');
print(gcf,fullfile(outDir,'fig3_模糊规则收敛.png'),'-dpng','-r200'); close(gcf);

figure('Visible','off','Color','w','Position',[100 100 720 420]);
plot(tcmp,y_fexp,'b--','LineWidth',1.2); hold on;
plot(tcmp,y_fopt,'r-','LineWidth',1.5);
plot(tcmp,ones(size(tcmp)),'k:','LineWidth',1);
xlabel('时间 t/s'); ylabel('输出 y'); grid on;
legend('经验规则表','GA 优化规则表','参考输入','Location','southeast');
title('实验二 模糊控制阶跃响应对比');
print(gcf,fullfile(outDir,'fig4_模糊阶跃响应对比.png'),'-dpng','-r200'); close(gcf);

fprintf('\n=== 实验二 结果 ===\n');
fprintf('经验规则: ITAE=%.4f, σ=%.2f%%, ts2=%.3fs ts5=%.3fs, ess=%.3f\n', Jfexp, Mfexp, tsf_exp, tsf5_exp, 1-y_fexp(end));
fprintf('优化规则: ITAE=%.4f, σ=%.2f%%, ts2=%.3fs ts5=%.3fs, ess=%.3f\n', Jfopt, Mfopt, tsf_opt, tsf5_opt, 1-y_fopt(end));
disp('经验规则表(0~4):'); disp(expRules);
disp('优化规则表(0~4):'); disp(bestRules);

save(fullfile(outDir,'exp4_results.mat'),'Kbest','Jbest','Kopt','Mopt','Jopt', ...
    'Mexp','Jexp','histBest','histMean','bestRules','Jfexp','Jfopt','Mfexp','Mfopt','Jh','Fmean', ...
    'y_opt','y_exp','y_fexp','y_fopt','tcmp','ts_opt','ts_exp','ts5_opt','ts5_exp', ...
    'tsf_exp','tsf_opt','tsf5_exp','tsf5_opt');
fprintf('\n结果与图片已保存到: %s\n', outDir);

%% ================= 子函数 =================
disp([histBest(1,1),histBest(end,1),Jh(1),Jh(end),min(y_fopt(end-99:end)),max(y_fopt(end-99:end)),mean(y_fopt(end-99:end)),mean(y_fexp(end-99:end))])
assert(abs(Jopt-min(Jbest))<1e-9 && abs(Jfopt-min(Jh))<1e-9)

end
function [e,y] = sim_pid(Kp,Ki,Kd,Ts,Nn,bd,ad)
% 位置式 PID + 差分方程递推（Ts 为采样周期，Nn 为仿真点数）
u0=0; u1=0; u2=0; y0=0; y1=0; y2=0; e1=0; ie=0;
e = zeros(Nn,1); y = zeros(Nn,1);
for k = 1:Nn
    e(k) = 1 - y0;                                  % 单位阶跃输入
    ie = ie + e(k)*Ts;
    u0 = Kp*e(k) + Ki*ie + Kd*(e(k)-e1)/Ts;         % 位置式 PID
    y0 = (bd(1)*u0 + bd(2)*u1 + bd(3)*u2 ...
        - ad(2)*y1 - ad(3)*y2) / ad(1);             % 差分方程递推
    y(k) = y0;
    u2=u1; u1=u0; y2=y1; y1=y0; e1=e(k);
end
end

function [Kp,Ki,Kd] = decode_pid(chrom,range,L)
% 30 位染色体 -> (Kp, Ki, Kd)
w = 2.^(L-1:-1:0); K = zeros(1,3);
for j = 1:3
    d = sum(chrom((j-1)*L+1 : j*L) .* w);
    K(j) = range(j,1) + (range(j,2)-range(j,1)) * d/(2^L-1);
end
Kp = K(1); Ki = K(2); Kd = K(3);
end

function J = eval_pop_pid(pop,range,L,Ts,Nn,t,bd,ad)
N = size(pop,1); J = zeros(1,N);
for i = 1:N
    [kp,ki,kd] = decode_pid(pop(i,:),range,L);
    [e,~] = sim_pid(kp,ki,kd,Ts,Nn,bd,ad);
    J(i) = sum(t.*abs(e))*Ts;                       % 离散 ITAE
end
end

function [m,ts,ts5] = perf(y,t,Ts)
% 超调量 σ%，调节时间 ts(±2%) 与 ts(±5%)
m = max(0,(max(y)-1)*100);
idx = find(abs(y-1) > 0.02, 1, 'last');
if isempty(idx), ts = 0; else if idx==numel(t),ts=Inf;else,ts=idx*Ts;end; end
idx5 = find(abs(y-1) > 0.05, 1, 'last');
if isempty(idx5), ts5 = 0; else if idx5==numel(t),ts5=Inf;else,ts5=idx5*Ts;end; end
end

function [muE,muEC,MU,uG] = fuzzy_basis(nG,nu)
% 预计算三角形隶属度与输出隶属度（论域 [-3,3]）
g = linspace(-3,3,nG); c = -3:1.5:3;
muE = zeros(nG,5); muEC = zeros(nG,5);
for k = 1:5
    muE(:,k)  = max(0, 1 - abs(g'-c(k))/1.5);
    muEC(:,k) = max(0, 1 - abs(g'-c(k))/1.5);
end
uG = linspace(-3,3,nu);
MU = zeros(5,nu);
for k = 1:5
    MU(k,:) = max(0, 1 - abs(uG-c(k))/1.5);
end
end

function Umap = fuzzy_surface(tab,muE,muEC,MU,uG,nG)
% 由 5x5 规则表计算输出曲面（min 合成、max 聚合、面积重心）
nu = numel(uG);
A = zeros(5,nG,nG);
for k = 0:4
    Ak = zeros(nG,nG);
    for i = 1:5
        for j = 1:5
            if tab(i,j) == k
                Ak = max(Ak, min(muE(:,i), muEC(:,j)'));
            end
        end
    end
    A(k+1,:,:) = Ak;
end
S = zeros(nG,nG,nu);
for k = 1:5
    Ak = reshape(A(k,:,:), nG, nG, 1);
    S = max(S, min(Ak, reshape(MU(k,:),1,1,nu)));
end
num = sum(S .* reshape(uG,1,1,nu), 3);
den = sum(S, 3);
Umap = num ./ max(den, 1e-12);
end

function [J,y] = sim_fuzzy(chrom,Ke,Kec,Ku,Ts,Nn,Nitae,bd,ad,muE,muEC,MU,uG,nG)
tab = reshape(chrom,5,5).';
Umap = fuzzy_surface(tab,muE,muEC,MU,uG,nG);
y0=0; y1=0; y2=0; u1=0; u2=0; e1=0; J=0; y=zeros(Nn,1);
for k = 1:Nn
    e  = 1 - y0;
    ec = e - e1;                                    % 误差变化（一阶差分）
    E  = max(-3,min(3,Ke*e));                       % 输入限幅到论域
    EC = max(-3,min(3,Kec*ec));
    ie = 1 + round((E +3)/6*(nG-1));
    ic = 1 + round((EC+3)/6*(nG-1));
    ie = min(max(ie,1),nG); ic = min(max(ic,1),nG);
    u  = Ku * Umap(ie,ic);
    y0 = (bd(1)*u + bd(2)*u1 + bd(3)*u2 - ad(2)*y1 - ad(3)*y2)/ad(1);
    y(k) = y0;
    if k <= Nitae
        J = J + k*Ts*abs(e)*Ts;                     % 离散 ITAE（前 5 s）
    end
    u2=u1; u1=u; y2=y1; y1=y0; e1=e;
end
end

function J = eval_pop_fuzzy(pop,Ke,Kec,Ku,Ts,Nn,bd,ad,muE,muEC,MU,uG,nG)
N = size(pop,1); J = zeros(1,N);
for i = 1:N
    J(i) = sim_fuzzy(pop(i,:),Ke,Kec,Ku,Ts,Nn,Nn,bd,ad,muE,muEC,MU,uG,nG);
end
end
