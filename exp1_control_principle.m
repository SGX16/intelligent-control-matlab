function exp1_control_principle
% 在脚本所在目录建立两个独立的 Simulink 模型，并绘制六题的响应
out=fileparts(mfilename('fullpath'));
for q=1:2
    mdl=sprintf('Lab1_Step_Q%d',q);
    if bdIsLoaded(mdl),error('请先保存并关闭同名模型 %s',mdl);end
    load_system('simulink');new_system(mdl);
    cleanup=onCleanup(@()close_system(mdl,0));
    add_block('simulink/Sources/Step',[mdl '/Step'],'Time','0','Position',[30 95 60 125]);
    add_block('simulink/Math Operations/Sum',[mdl '/Error'],'Inputs','+-','Position',[105 100 125 120]);
    add_block('simulink/Math Operations/Gain',[mdl '/K'],'Gain','1','Position',[165 95 210 125]);
    add_block('simulink/Continuous/Transfer Fcn',[mdl '/Plant'],'Denominator','[1 6 5]','Position',[335 85 465 135]);
    add_block('simulink/Sinks/To Workspace',[mdl '/Output'],'VariableName','resp','SaveFormat','Timeseries','Position',[530 95 610 125]);
    add_line(mdl,'Step/1','Error/1');add_line(mdl,'Error/1','K/1');
    if q==2
        add_block('simulink/Continuous/Integrator',[mdl '/Integrator'],'Position',[260 95 290 125]);
        add_line(mdl,'K/1','Integrator/1');add_line(mdl,'Integrator/1','Plant/1');
        ks=[1 5 10 20 30 50]; stop=20;
    else
        add_line(mdl,'K/1','Plant/1');ks=[0.1 1 5 10 20];stop=8;
    end
    add_line(mdl,'Plant/1','Output/1');add_line(mdl,'Plant/1','Error/2','autorouting','on');
    set_param(mdl,'Solver','ode4','FixedStep','0.002','StopTime',num2str(stop),'ReturnWorkspaceOutputs','on');
    save_system(mdl,fullfile(out,[mdl '.slx']));
    fig(760,300+100*(q-1));
    for j=1:numel(ks)
        k=ks(j); in=Simulink.SimulationInput(mdl);
        in=in.setBlockParameter([mdl '/K'],'Gain',num2str(k)); res=sim(in);
        t=res.resp.Time; y=squeeze(res.resp.Data);
        if q==1
            plot(t,y,'LineWidth',1.5);hold on
            S=stepinfo(y,t,k/(5+k),'SettlingTimeThreshold',0.05);
            fprintf('K %.1f zeta %.4f wn %.4f Mp %.5f tp %.3f ts %.3f\n',k,3/sqrt(5+k),sqrt(5+k),S.Overshoot,S.PeakTime,S.SettlingTime)
        else
            subplot(2,3,j);plot(t,y,'LineWidth',1.15);title(sprintf('K = %g',k));lab
        end
    end
    if q==1,lab;legend(compose('K = %g',ks),'Location','eastoutside');end
    savefig1(out,q);clear cleanup
end
s=tf('s'); t=0:0.002:20;
T=feedback(5/(s*(s+1)*(0.1*s+1)),1);
u=[t;t.*exp(-0.5*t);sin(2*t)+3*cos(5*t)];
fig(780,480)
for j=1:3
    subplot(3,1,j);plot(t,u(j,:),'r--',t,lsim(T,u(j,:),t),'b','LineWidth',1.1);
    legend(['u_' num2str(j)],['y_' num2str(j)],'Location','eastoutside');lab
end
savefig1(out,3);
G1=(22*s+1)/(s^3+5*s^2+23*s+15);
G2=0.2*(s+6)/(s*(s+3)*(s+10));
G3=5*(0.6*s+1)*(1.5*s+1)/((2*s+1)*(3*s^2+7*s+1));
G=G1-G2+G3;t=0:0.01:60;
fig(780,330)
subplot(1,2,1);plot(t,step(G,t),'LineWidth',1.5);title('单位阶跃响应');lab
subplot(1,2,2);plot(t,impulse(G,t),'LineWidth',1.5);title('单位脉冲响应');lab
savefig1(out,4)
H=1.05*(0.4762*s+1)/((0.125*s+1)*(0.5*s+1)*(s^2+s+1));H2=1.05/(s^2+s+1);
t=0:0.005:15;fig(780,320)
plot(t,step(H,t),t,step(H2,t),'--','LineWidth',1.6);lab;legend('原高阶系统','近似二阶系统','Location','southeast')
disp(stepinfo(H));disp(stepinfo(H2));savefig1(out,5)
G=10*(s^2+0.9*s+9)/((s^2+0.32*s+4)*(s^2+1.2*s+25)*(s+0.5));
C=1+5/s+1.5*s;T0=feedback(G,1);T1=feedback(G*C,1);
disp(pole(T0));disp(stepinfo(T1,'SettlingTimeThreshold',0.05))
t=0:0.005:30;fig(780,390);plot(t,step(T0,t),t,step(T1,t),'LineWidth',1.35);lab
legend('校正前','PID 校正后','Location','northwest');savefig1(out,6)
end
function fig(w,h)
figure('Visible','off','Color','w','Position',[50 50 w h]);
end
function lab
grid on;xlabel('时间 / s');ylabel('幅值');
end
function savefig1(out,q)
print(gcf,fullfile(out,sprintf('L1_%d.png',q)),'-dpng','-r160');close(gcf);
end
