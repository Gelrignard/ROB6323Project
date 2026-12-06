#!/usr/bin/env python3
"""Consolidate the audited G1 project without permanently deleting research data.
Default is read-only preview. --apply moves files within the same filesystem.
--restore-archived restores selected historical project files, leaving G1script consolidated.
Stop Isaac Lab jobs first. No simulator/source edits, no cross-filesystem copying.
"""
import argparse, base64, csv, fcntl, hashlib, json, os, re, stat, sys, zlib
from pathlib import Path, PurePosixPath
DATA = json.loads(zlib.decompress(base64.b85decode('c-qXp+p=9pawPaGWA!YlGBYCbqBnKVbdPLm)EZUy(>xr@YZa|oAdO^6qi*YeANK{+Wu2WHz{1&^U=;}v=Z57gG9%n0BP0IjufG4bzWdeR|G)q9SKrs4e*de#|J6VLFn^ryeyTrx^WD3bfBk06?|%Gs%zqnR{>u;F{O+4~_1l-<{=<Lt-kf`p^oQ?%{Fk|2{%if_+kgA!-FW%!H}C%V<9FW-d{wVM_B!UvZ|58-y!_LD`KN#Whu{A8rAQ5R)cJRR_+EeYH^2JvoBuIi+Q0uafBe<ohvH%m`ZvG&!%yG*VZOY>hkPp0r;s!RCn4gW@;ATw=G}K=;z?r^@Bco8P_jFI*6(Yuh)>|Zd;Mwt?z<oU9e+A7{OW)G&Bqazzx6Nw_^$u)4-KCpL=C1dq8~x{Pv8CXKfZ_O{|s+ttvRN!gO@{0(cQum?}9|H>Rr@5JbNR&<hJm<`&<L+%K^`8@p1aJgBLZM<y&}`QW8tS;RU!YJpT}Qx9jsVJk85V_kIhn;FWExr$FTdE6~ScdwB5?@P0e{ckjl({PEpkJ&9ie&zg-`>J}bWZP~z!w4F;nxnTRf=hNHag$=xq?!6s6rzOL9wu1*VdG)vOk}KGhlDsP-TX?~}6`tR_mi+nf{^VV1TFKdLTZ9Q7a<lzX78ucM@-gk#XYh|exCswmfH2{?MlNL=9+E%S;0;2JScNLya@;$ZAa6w&J`>@8`EO@r@z2OsjiG1B`@m-^c8e?*wGu=2E~h)I^Uc0RzI=85=DRxl--ZA0wGo4#Wd*-ora8y#<pyeY*u5cJ@TUIGGR<#?DqjlqKg^%1`#S`)*H|@86HQy6nzA7>++xMA2pGjHqQ)JwmamRgZlK1xR;y9>P|4CZP+fFcqxa#S_YwcKp}xjBqm{Wv-s6mU<AXq3lgH|nk~PIWPI)`dyu%qkYp1^Zorg(3Y}NEvHZ2xQDtEjRoa<|>*rCbA;u7|1NPB-P_RGOqUjEZR{N^_=m2oaw-vSL9yuSqsle%KbBq@pQ4ru!7K<(D3lGe<nZE0+=3_`lWT0$@%)R&z1B1G~p2kQr;PG7MQ)7k(P2iAJ4wt_F};C`JrXKoKv-B$;iKj6%NiK#lP7TxJ)Ja{R$)DM!mAihYjgkSd?Rl`?=`eD@`@N#y2PPeu`S3q4ien<?Y5AGOiw)j0feFVG>?|YNa&0yo=wysD(^wc)n6CA@Knqrg2ymv*KzB<;8E3&vO%i6_K33v&4=XT8`6fIs<(-y0_Uk=s}u1LBM!`D4f7k2y87bnSOh99{jJ}rE8p!v@>J#gk)TSuhW;gn1!w85F6z>0uOSlZ_hV)=?VUoF{|yC1cVeF_h&a<gQiJzX|IM9FuuB<anTR0y^IT)+A0KYlyw5A|K2gc<NReu+EE_TKM;&<}O4-{JIPw|-Y6IK4?B+x2(A+Ec))EAcI0<1i?$zRf*DfWj|tz#^Vyg%A%eg+18#FtFdf`{{@8zI}*YV`&=pvJ_Gz=mx5S>t+Xqt|9E1QOZw%`Ub21Im)!zB$?Zy#cQ}tO9w@aF)fgKG0R?=X7>cN%=5p+u&zst(XYK>A+y~EDiodsFnmjKFHW<61k{HJw!bp#$g|hl_bIag0&kl|96~N41(tPt@{k|miT~xh_QxN8`p@|H5uQnXSgYCgTqT95QZ`5pP6-mHSh+(9v%Vc^c#Ktx`%B8fuWG69vx5LrZmk+Uu*T#J;O?XxvONOpe|z`C{M{eFtv}$Q##{XGU*WarW|AuV9h<e>Iwuq88qg-i5)XHrQ+x{EFLh6Ug*R&rQ)Ta=k}E-O@s=ovJfhh<w`an+ydCc@O&C6Qi1wfU`0ckJ&Uj1tZ~|&A1sAv0jAqep18Xt(Ws{hSraMW{5}t!j!snqA{{i061$7#>6bS(q3-UEQh&ZfNEZ6svZ4WO#30~ZszkGo8YJL6{Sx7cgj{6FP;_=uw7R<`i-OR+1_j_to%2$UN-z&7fM!_D`eM%QnYlAOFM3P`3>7DdKaqj2Bce_IGx|-0uo9o`08mR0o8A{*>%>PA~q@+Dm`Fc?Q+SM3>1|E377rhhJ+r5Zz1s4v*0#CGcHO2d{fbRdS->#1uvbI!u+{O$%vC3^qEIF6pZN0!7>m8`!D?t6tcmMW(eRCgagWT{lrTvnX5^v*2qB1M$9k_t`JyQKjNWZ_2w60`*^}Q&=BHj3*Buo=U&2UAs-<&>v1*Au%*L}j%eUP}%T{9OF^_I{g013>kmV)0qT%W%J(EsO;^@pG44<AF@rYj}KwijhFZ8AnNLw{oN0<M%TLnz^EY}Nnz`yb}~49KaMG&Sy5a)LIwRcFb2Fe1<@{#N#oAF^j}82lkcZ%f0#8a_DTgYUTyF(&uvbJ(V>VM{z~x{WdT287nA2(SBkn-b#B3GFt{oG5K`*0ImFr=bWUWd|`DaNv8eJ@bCSN_ZZ`@R<<*L=<`$tB1Y9j1e;O)&Ug|2veRAmQeQV^X+Hb_YrPc?VcpqdsaJQi>0sqnKl)(ZCHEC8cT^WB7E*K=3fNHzf_4iH~T{1+#fzL>AoTFrI?RU)~q+$!z{lDm><r1rN_S9K7yo@Y$Kr|kR2^)5p-`)fz<t+7(YX#yvM3KVzqtER8a(qjY5g08MgGG2>Y$6;TMJVgYcZ$O&{Hz`Y^KfTQ{VlSu{EIX@3M-)V>nddz$6_HHIiH`n||ba5y_k;8ewFGBARD5&`Ss7lrkMU9+#vLc4PyDw``CAzRKorZ<-7?uopXUli8ARNB;@x>LCW7Xjtg1%t`^BMFvL&f60fc<8SL_l_QY4|U82hq^Cbg$LS-(Hw(wM|4ehpoXsq_4_+eowQZKA@)~0tT^4M(PYqXJ}G4Rei55~C8!@)q%jqfH1@ZUgjYQ_8jW|5uza1~DF7@Me?eeB_@*{O&{brgI0AdWMG7_q;UYdkpSivEwy))zK0}N`dOHp6&K(dQ^xoRGh`Q)Cl^|iyo}&AuA^y{yC8(Dma;IiP<7O$R<Sbi)ua=zmggAaJZ~Up0!~1+g%D#tr&n=5=Fne%DEO;+j_9tlgqNiX!P7JsChCknr{ByR!Vp^m6eYQb^g-u3VfIy*EL-uzv+EIT_V7m*Tf6g_`QJc>->`w<%zRh{U1qo9Ppbi$wezhj|Jb>Y|0RAb{kflJH?5j`UW&F<FVp)a&j?Y5Jy#bRw58qav?gGkR4hXyDZhm|JgZ$m4vf;Z}oY3EjU-u<8CB<I=$UiaqJiW_vY!Q0r@@+{%P6Am9Q^Lpjut%7FPJ|bZ32Rh1of`LasDurpPvYo~;C?KYJxR#!7X?@Ul<kx`z3i!<CwIR!t%Gf`tb?k*qh7NAMPdE0jD2@2r2Rb?U`>9L_e3ax0#BB-?5|XoEME!hy@bR2`%CJo@73MA(_@>{G?%duz!)@{-|LsGzbLGKxr5h6>1*9t#^QD&9C{Vo6<h)E?xcIOeI>Y`I24}C=eBHLBIZhQ8?**4&(grGF5fY3{EBElaxmPpmRb6pJBNrb8!4{-5TI-(anH8-E1~_k6mQ(LKBPOxr3khgDIT$N!3cR*dT-j|enDVAc;gUfSY@9kEX5bMIiX?cUoOU@MBS5$^0mD2XGn2`Ov5(ZS30tthTlkWNEt9lkcxW+I^}C^+s{4@w+R_%cM8mcmQAq^55lA3S1juNnMQg0{(VpZy8o+YMJxKSPa0<6+T=&YvarfQ@w(%NV2E=MD5ZN<ehz_^^A}=$U-mgtS#G2~P?daZQi0xsQC&6_^?RWH;XtG0FE#4nq^!cZS`OQ5v?j7SdlYB^OVJA}26YcKJR0a1Unuxs(ABF1ANKcY{rgjj8-oVkfpW~X?CxC>r#u=bue82#lg_$Y_rdO{08`sQwP>txfC{*0(l;|>``=&wW&VT@^MjvtmEco4w%HP_#<K6L0#<dCn2;bE(@}+%Qo6HC-zwYxkNU&6|Gx9RH|^nQ_5T|W@K4|U^qcQ~_d5ip4>zN}oj?5LW3M{Kwcfyu>pmNbt*p0Qs}xR{M{!0!oVTdGdlu^a2GoDGszWQS>AsoOaf5Gz8h%Q>H}7NKuj)4!|Gr0kd(k$;FGn5Yhg3g;(3F11X9eePR1oAXbdVwrv;WH8XL)%NWN~kYoJM6m`q-D>LCJ0)D|IZdVuWqOIYQQFLDn}x{<8pV0tRXEP61HZv@sK7pEiDuFJO=QF@EgShz=3ay>&;wha9a+-5WZ2e_Ta)1=+wy;MA41mJ;@m^W!1E@4fdn$OqMmdBrIq@9+7k+xTsR5h0Ee!nWMm&X?Np{r30Y%x}jx?|%2c&3~=m{`xQBIK`KL^}qgM{&euHg}D3jW8s$mTZu0}eu&5~zhM-{SN-_MZ-4r`ci;byS12rdXBz=8M`3JKg|ZF1OQ?v-A4@X+Q2*^^63e?jFQED9hx*Mse0KAs%q4`P@%Blvryy6@NJV#**?7{Aom+h7lm7On`F%?N@UkjMUx43&GnW?+C+6iNuQ%la+I`~zMObkSN06`@WXEaLK33Ox>7oC_%Rm1kmgQePb)@J0*rISn%jO^xbQ~g=y=r3Fb-2S*f9!<z%2O9Sv=jU5hZZcvkFI2&uoZ3}8XhQm>`I{C_t+7Yhdgw4d}uvAwBj%M=tHvu#b$k|VL=-&g5SB?FR47{p%XpkpB`CXTn_k&zwY(j0HObB{#m>P7e59B-!ADE2tuB+rwE8$*c|F3CgvD_9w6U-_irzZ10UV4S;Fm+3s5*8A*~VRj&j#q6#B7r<|9$O`|joYZ$4!Vs9$&64Gz*jg(x|(=u7erM*LV+$unSlbVobv%-h30;nREeBNFC8wrfhBx~9IbKTs}x?#{4ex7<j0UmV|=Abb60ixY*Fp8>_^E~uC{3(6G`1)%e}Y&y|#L4AzKKODm+R+DJj>}>;G^Du%B$G!gD-nM6A_z3Coh+WJMY*vqg)v$Sy+ZJ~6&C7G1+I#Rtce|Cn`{>K}Y_0wp1{gHtP@qOAyW5h0AxVE;82%G5ig&j#OaX#fWEVHpiG-1#3gf&FK4A)R<#r#abH&(?PyoiZds(ynj2Qf<0^DsO8tmW_*hWI&$hyIR-=aJd!zcE#fz{>BCXfWdWr-I_%6=0(D4yk)-+%Y*`0kHC{ne8@$n>-&eEH*q4<dIHoC`!_V5fG!E5ZhUde~OD2Bv%>MyqWs1KHrYo*<bvDwxL&AFCL9G?+hyx%~01QT#5<;S-Q`$x?`$;y1wuL;3lkl#fG+G1vx53JUH44w!b{mN`{<Hk2C<`0>rc=@XkMUf301LSY_YYZS5Yvm^P$PO;4`IAMJqB1kTlcO4b6Q#ActNIq|yh*-?GI8u!4FykHEa@=o|pBu-g_K4)N*&|TnDG9i3iDir9K^m#JmlFO80u1fsDk0GjZk=yT3AF0y?Y`%RG5m}WKEX#2{WtN0<37}7g-A*}PbI<oCqnq~_{?Rl9@rND2Fx+R!?A^w>NbK%2ww%vrx?4XTc+q)&~Ln6&$}6WFyZ-NKEW3yrrSF9ql=CtJFdHJu3H?>uFrmUe|c50EPrDNHZYC6Mvf4;H^hS|`$aIH*zfr64Hy$}FAtC9B;ElNo)6{|t14mb><qycm9PRYVA=NB?d|UNcmAc0`u$Je{Of%AvGxxg{$501emo9XH;>FGgEHC_hG74)F?Y&Xdb=|!n8Tj@#L3@zV&^xROFnVnREHG(wz3XST%Pm9@kP@6Cl323PR?!<H1D4ndo(5QcDI7?#1A+<x%b5RqwhFz4AK6HS&_iL$YuY;>ETa&oH&2-iL)0C`zPkLta$ewn}75Z<2iX^{=*;Ny}Yjw_~gU$R(!eh@R4QhF53R#?THUB_E`^~Q^|MM3U?$NMfUrLfB1fU`ICEQ`OP=)-aoe6h8eJz&1LBKk8L7J<MzHK9y`htA6x(Ywq^g=Ih1>k9Tlo17uheBXwQ4>AOG;(f1kUM=$sX^J4-trSIe^7@5}gLPx8|b-*o6feF^d70g<;w_79wbu?L~shnHBM^1vBu`Qr~9k8Ate2Zp)}#r%FnBzeXIi)Rc!9yr|#hsompftj@7WTHC{oSyu^`HqKk`L-?fhX*c9$i}o^!`VOOfj>#=Qq((Zn8oT;&Mxd9*q-sgt^PQ_{pQ{L=rgOB>}efTq;jZS*!$!B1^W)+?Z;n#|HmH=KL&;J?H_)95Ppbr5PrNK|5A7kUVcqK$M@y_?)#r!Jv5%E$W4a{<E#)4<@8X({<Z>%lbm1OTbg}UNfVUY=d!Tc+$gd@Tl5$}Yd+6t!B_Uc_01(tYh8Zjmi$Pyx-;hf``Q2d_uqZ<?x!~(PS+4aex`H`R`4Zk5C?Y_XQ7)*kuAY`1>hK#A7O@Ghe%#MOSi^eZ@ISF!kP$et`D0mRIl|AOAkg2ymtVH8#PK3^GZLsu!{&7TN9tlJ)pwfSUM+rJ@Hz>NE5NK#IZ(BJ%!e1tczb{bGQ-kYTT%E;S;sE@p!=H;-XfLcvg1q^6GXb4(E81YHY=YiMQlkok3te7}l-4N=sPFE%oW7H;Yi3#W#+mYq7<ioUYj)i}*uD>%mxFut9gXBrLH*$}Ms^=1wrbaKx<*@_41v_M;DNJYac=NwcLd@jc$bt_VoVv_ramSiF*RFZxwHTuSS!`97-2O4YFCG-J_~R#tO;E||@xVT<ywNWJCCn>nIAwl|yU7V$OTLnq6=kcD+LZig6~^yGV*u57ieDOKThrGO);4}M6jvLatX?x}e=*D+SqMu*%jR^~$bcs$~3z6VN{(gi+-%5iJr^KECKvS7pesSUQBc_FGo!uKxD8|3kDcnL6jh~0Y)3ok5U=fb?KMoo_e{Awq<UC)A8*n(?=T*+F65jN&M^6-?M`0Am(-@1={TR36IbZ&OU3&)7N{f<lzduUY)c<6*h|9&&MyPHXOZ<td`6#IdPbo<S8?gchn3W(976<$Od;#j8N$74)4#W~S|4?xYXoM)L4E_Ptk#on;`^tgTV#<g{W*k45q&Z0b$Gz)vgr?|FKO9QK7rI8W7#T^M6A9R8NWyG~GoL>^s3<%+{{@|SN&`X<sx?@J#qY(#p4Kc?`@**eC$M=Z!RV43Irvw-hUZgTRn5)km;trqbM&mAN#iV<<Pn}&&YNWi6Vr4u5v0O#0tVIt{!+Vbz&e?|6qJppF9Am3pdroaEI!*;m%L4&07V9mP(RG5lxV*q|s%aevB>5SuS}v|?1jMNBXhd`e@redZ&?H1s;1EbOK`fZImPqW&Bl7zR4j!bZ>K8(07}epOu7QQXU4JyXd^BRciWvGsz{a90d&K7|3B*3|ovKO^FR@@xTZ)K;UGWtNm!%;F<^`qz?l<xIjKz*;8YRab<`WRx#Z}Gg^`Jc&xZ@u2S!N1H3mcY3ip$x8+CrqaI^!DMak$1x5Tc@mFU93%*wtoK-qtksCm>E&5vRb`OhGp%%kL4N$!#AxL6jO|xk8ZF4zJWwtGTKlBjAn4IGxT>hHK!=vJNsFrPd6!@(jcmS2gsOfCj?hxV^7F=a_Pj30pQra7Tn>UZN@$hRtGl4N%gCe|mR@D6ClBqn9KjEj(sTqlG6R&KD6EI3lo9D(k#Qe2PwkvQ4TP#GASaM+xnc9JFU2p+$}dbj1d5jtVq3+bIe*GXs_DSP+j#d_NrD_U1gUDY5YwD?5wq0m}*Sa$r&jPYv-qb)Q|V&}dlGaLi!yZ7xeN{Di3;HhX7UCidQHfYz&VJ_qnM6GsjSfv=6W-^OPFgU~&}`m6MSkORKiXIk0!?3Nz|JS^#O)=TlTIIHmM-Y;<RBzd_oo<Kmt#c(W;kiuGHlCLe|vnqEpxd|5)HD}*ylQ4kJ0aWda4JAWrP!toa(*+p63AH-=FXqzQ@=rjVuh|&;EQ=@Jw70RG=Wpo<#Xzc31&JDSb>47Z8O|)vif9}sw)ui4MYzJ|4WnVxLvIA^;o7`=JmUK%-fv^|IT@+`rian{ZG19uhr!}-D}-a(RR}&0_Au-0#9Y19j9m>$QP+fmjBy3*@L@}9#-gZC*v5L%Z?UrvIS6mG?g5`jH8yC?S>e8VbO?h$473x_T#Inb*v#4!`}p==7Zin)G+S)aOu#jt5RCPzg$+^*q=B73w}8)+H|q3hl9VP7J`F}OpeDe;JfZdiux|C>4DKtoma1e(6uuOv0iwA-1Mo$+m0;e;9vW%yw&Z-O?CTm>&<*y(qEIO1h=3zG57&c14ufzYG!1YQRrsvY#_V%=ws{MywZ|j2t7|$&JwlV^v^VjIQg_#!P0tlA(80ZA#h$L>p`$WeFxJY!r=bTHH;aw1fV#vHGxzZm{B*hqn6(Z}*Q9KF@^PNTp%q9W4o4VZ)f4!WZ)y!BWOTgj)%-y0(mIn!?+GePdQCI*C0(AuFZ0Ds%+zP(mE#om+~Yj8!51I<FmUI__7XO;Us0>BRV$=ms^-R6qe>I#2!Yxt&PB*5UC~;2f`!XP!14H5h$Nf3xc7ih>G5RXRiJ1CTcMR$p!XXqFCmgV2s1PVc6C`Y5q!NbU~qm$ECx4fO)Wo|Pk&an7=gmY9kF(hyP3D=^Iji^@|48utB2mU_l%Ai#~p8S$MpiZA@zIS<R10VY@xv4#FtNJi_7L=v8<dJCldwTzF|AJ51VT6@(DDixK$f=5aby|8B>X)XQo{85H`sG;f)IAjxWWRc__K0p}u)--6HlE5hFAdULJDMZzH0eyYBQbo6|J3rCxy=v>n=o{nfF@G{Bq8!ra<QF7*VRwwARC4m4$CZQ}`u!&Sss*>Ek+#BX`6ov$W<kw^Y35S*>)^o41e5rtiy^7O4Qs5B=PWXNUk_|PCN<h?$szCQu+N3z9x#L;Is6{xKJ5vrZ<FJP})H&D4XslP%&@as&kCw#u(XEiS)@irQBQIJK(FIoi}PGaj%L44K5G(l2cYRY@W=M+S=#p2VJJu!?hC$=mL8Dt3PPilyh1J>`2Wg$$RSJxrk6QWTNc>-d+h*&&S6vvdhd<XH_bG6nH&g+1vwc3VRgk~u&!d*318srQj1ess*?1DYc4c-#(_0-`X5EX9`+r?Ea_yNvRkX-y8@yT-q9V9kj?k)3ftM_j56uh{At=rZbWd#ER^hX&FSitBL3mr@lFIDsjh|@*H>iltBZkt;d2jX*Lt!YWE7Ms=8ydoK2?05_8%@*<ErX{FU`0IeZtCOR$N~@{zFgmt1pMm(|s>Yjl1#&ZneJO;UZzk4U>sp?rA_^y6r-AO_d#A^aj?*>u;O{;zjlIZ(9!~{ti3wIP;FO+#IA2A~0}3WxWKWk~-TFvS)_&zBhl#;z;jP=?Yx9|9E)XvZynY??5ge#)VFxrsGL~(%vL284BZs$cBgvslX=96Kew%gC^MOEe4aACWs`T2$x>u0ZzA~LzXSo%-Ck99yfv@%v-a4ex*T{Ga?vVFS0DQ^B#_Kaji`uvk$7fAmbp+oXl&K1674)`;r#D9RmU|FCLxGmzWwIr;<pEuq6tAZ&$7{V$KzubEN6~^n8CZ_7MQrDiguy%+xHHHG;;$UNZ5Jy`=JKUeduQv~eTVj?h=qQG%Vr~3$ocq$Mg0-L+eKXh8?t3E<vst<^Rx<ucZwXG>*1?cVVnIFWAF>X$@MsEfud-}Hh={*n)9<dkAkqIi~9ZqPpubsae>QGwnlR04&e0a%*S|TJ2X9p$2*ZxYN!)bW5Bu{aTqS!gL+u)Ze$y)Pie(Zo5ANN0KRJB=t2P-R*^e^PkwqRNCtRE?|mRj#SE9tD@Yti)Jo4_lsu@GRYc*d48js}zhF&RTm1nCAUA;Rs)dg;SZqei+qBE8wsr<C+63VTE&&1o5~%}BPcj#C!nx;KTKB9XGCW)!rAbH~o-VM&>Ip(IT>~7QMm80I@A9?>d@jRuJW(1F+Nz2d1wZT;mE*8DMyw0rsKHUsS)nuF$M8=zPPE~B?N8vB*)9SuC4gNz-t65cKm2(Q%ZOp6KHOZXj=37%$!djFr*%{;Y#wk8?&8*`5iYQ{AY;e~Pl!w9B495(yI@n;eIcWr+u~~(&8M31eykP*!LUFcDW5_waSD%t;Ks45^?l#e$eTYcGeALaJ$Mg)P9~9azit{2AEXOL_J#cfb??0{&F}l-hxWS}P@Kzqb0zS78l!*+U`v)9_JU6y_0Z5l-oJRZIs2kaBCBKB{g!+C_O_@uUNJqn%juv(>PTSbo&~26Bv_oY&OT;u4F9&4t}w*+rD3g@SA|HJCerHzN&;>X`>Ti(zE^3X4Us<(%c}~#S~!Shj5hFB)kgW*p<%^29gEe9nT=c8N{wWHWoXwJ!3@9!N_qm~Ynep$=Ppo=!ba`7LtM@iL<E|9#Z_T0%^eyBB*-@~KXs|QGI}W9&z_pPSS$&MPwZIi>Q;!oJ;TP=GKoMOA_xBHt^vn;#HUQ+Krm^errhusy9SLWFfr*o{<u8UXxA{y%7MZ+$5C6&pbT;PWxcd#Aiip2)u;*1(%*Lcq#t!Yo-1vKhw|*13E?G66)%M{G=TH<$_fz3IS4ZcS`Zo!TBGaO29*_FmY;xFuOh~8Y?<UX6NnGQdh%S-cse}6-PkFogT0D_A*Xc#G3YsS0R%E2c*1d1uZh>1>h#UUJfDEruC8hhCgx9bJ6}!2r>cM|JlyDQwqm7f1)sw=!%0hLd&U91DjGW2&@2-?0pc`*_CmFCgj%sDAWjz%Ly|L(n6hn(nU3p#CmUmJ7T5|_hCx%Fxv@w*EyN@i^fb16Psc?Gav=Pv3bSqz;cO0V^%;mSu4>QbB#DCtWxuM=-ShAfNcSf2*tKE*&!VFXym0n;_@n=ZPt$n>>%!Yhl}ZrguXH&1(Vnr7^F_q;SysSuL38(r?Od?tYh?;q6JD0r*04BQn|;A?XU8Rt?~G}2KVYjw4^7h(2nt-9R((9;Ynj9l5JK3sGMM-+<%;LwIL2dtunA@$bxq)lzO6}h3JNnax3tKtc@-PI^#X+|UAj+ctmNl&0ADk4g1}(I{Agus;`60lSJvvS)x}RB5`%ltjId(z4jVgl*!^%<fY}2tPUX<?N*unzmOKIR)o{$l^b$Dp=}tI4)9Th?+5wg^`^2^cA8%q4>lJ=#(N&L-#+0@Y01U*W@W^Bwxh%&UPmf1@Et7~v4N+cL@?vGrs?Vof;Fd0_<29bb`2-7Lc1+jZ!~%!ro2tvkWUA3O!*a&ofE{zdU8AqZ1J;YX7-Y$3wg~m9YyqDebs-9Mm&S3k7t$OovQt4VHW6tuL$16PitQZdQBb@p9koZGLhzQS0KRD9M3;;0=<r~Bz$b=@-DrsSW7=`YX=RAU&W0W~8yr`z5cQS!*-A&?0z0#=LrdX=#0mxZc))hm!sd_Zi<WG^q|ftg3|m(q2_O&agq(&<(iSquzpVt*&P4qf+DL&ne&Dej;`YMgcNqlx2^LNl0fTjvpb7<?wyG(g4}9Wa<Ld!dZTJnm11flh*;?`$8@ZYv3qP#Dsy(lzj<u%=GSc%ZczS|r$`_Y3lzTQ2<w5cm@VU&^*gyww$Xl3e4F@F*KfZvrn46`8Pw`&U@ZM@@4#EQNJo!4TW(d*;rvg4FM`hr{8g^2G6DW@vvLWvUvVL)n>X=CLmxnIF%wA04^S&%c6<uI62rulAy$hy#epnbgRfC{gBRS2pLH+nK;H?$mhAHiyMULw#qjr`a=)m#?-RMwCUy}d)Bw~LRF<Y9O$9gM%kNAALu2_LAfL?%B(?pnYtyXZ4wPv2Z@N$|PRl`hWg*c`5HYV%cda|rfKzuPrg`WelitPkFv!#f7?kb$Y8l<uy5dXsCaNu`EV3CS<2j(~n-e9(vnle4<T7c%`!A7og#N*P>qY+=sQQ^@u8*{T{<PPGK(&Lc~3!Zz#=i1V0vtSnomFXtlT$gISh9090p2dNTkyTZ9+^+2M48&J$9NFg0DcF48BR=OL>7X@$>54(fBeYbvuyb2C-y!fMvBVv3Vj}R?+_|T<XGN@m177_Jh%aVrB1uHZ95A;jp*UD^IolZFcYxqdEN>01A*Qa%h6fD`U8AqfR_~w@+Iw>ba?(m#RWl1^zNFgilZY>7Y&ebt7J!`JjLJA{9PC{69$0$qb+*LXfl$Hy!H1>6s%!edtGFPZ-P~AkX^^$XL>+$4T+Y{LAilV&q4f|iIVQlizS^IqUgRjvHj30~p~dNEOuS&of^Nt^kKNlNZ*B}|zsl=+eIa<QhM;BO$xlF>uOiN%teoNP^p1^B#CXAa!jrMp@FO{pCn5x;$+9S?1EetnGEF?ERV)Ke;tXu_5EtaZ6IS)bjEzN&ocQYO7+Zb|Skn34Y;F_bRony;L|g`EfE7?iP?8FTtI$5Gp{~^_{}83Yoe{M~N3-@Ez?V!+amb<|7WQmSEGJj(6Fl{TqOS<OeYMyWFO5ZRY<-xHW~7UCWTAp8m)SFK{m+6g5BdGA<A)=@xTx8EC;G&K(|tHT%iHAPdWCKof6<Uq+ccXCfvO7Y?2U&*3Gx<JMxdIymUZ5r9<YRb$wBBR5nm0*k?A<BXp=iOekJ$Znkf(Ng258>Ar(KjcZ1Liflc-@e&S52!*#O}O*20wf`2M#PJ4olFXpH$f$t{fn-5L2*~aHKoQ9=bTl7N>UKk!4C<FI#T+J^V3UdQruOl)K$7WtOtM_FfL{E8w-@2Hi0@%csqo7<)_JB`o+RvF`OoU=9Nuig@Sa<@hFf|rBSl8mM(G`1j-5K6N>vL81@Zc0VdjjCA7LJZ%Fb<Bn2YgbBV9ZuJ@5dh9XA(AX?jG0^uLgl>AQEe8ZHB-hKxs71T?czusOd9ev0b%r=1ely$m|cu<lNCAEbuFFmHSgCFhC@BuPxJ)VLkIy!8PBz^9>RjjylCG(8ZI(E}kJ2FXpH$Cm$G;g6?&qlyfZ<bU-`Cm9muu0u;ba_7u#JQP>qVOpXW~5E7;GT!Hl+(|3iLdwB+<zL=xpoW%lgDch#m&;j_ghf5v4&8p3<Zi@dw63(TFYWPYBFgG;2>7&Ft!E|BrX+3A|c_<6#9uK%&1)S;E{W1M|pZhpv0?bxhaK3{xN)+^hX9uHl2=&Z_Hn36GS}7zqu+AZm*@~v68u-x%tHjT$c7q0%9dd(c63*v?;@Q(odrDI7^}X5cWnU(ww!A4ij<rfTr@g3`M`aS>)e&Z2n8!2yl1w7@KP(bi@a8wS&mb!0Rh10SokGV3#8QD;F;-uIzRU1xD^;wplptL4@(39&fD+JSn(Nus;NBb`Hi-RI#GD+G*ga!&?fyV~?nlQaU14R{Ye94@*dt7+Anx&sEOt{tFq9sPUsY<yLSAq<iDQU^By~?f9Ihf}JY;+F&0O;X@%a|1%^^)%b!{bHGK3UOGtP=l>aDx#Q|rz8N?7c9OppSrcvARF==f#p35c&{64~Pj43z<*<h_m01*dtGoJL0|;Dt5j3qj^<Exd;l3c@8;yd+S7vVw-;*+&}tg{ROE@;*KT@kJXm2@w+q``UgVpR-Jy@wQ?{q?^#=!0X`ta%x~lWlEWW9d11WzITf~`kK1cW^yI*vP*i#s@AKBBh^);6uD#L^Z9yJwqAn{ZKJdn{1{0GRx%biBxuVe6}&*p4c@Iw%^(Gemujv?(4J@5*siW>7$@Kt@Si(2K6$Q?J^S0Nqt7bDr%IQja@?R)!D44!iuE04vnk{O-H!?N>$&CYC{I9~E+Q@oAqKps?7IFC@wub`ynWRfTkGI9)78u_4vlq<aLN`Yr=BU(E*XEs7tbPNHl}E#^_BZG5MNx?rI>K@#kfhj9Ej7|#tl)avYM|A&nwcka*Eq>i=7QJqVIrAg>wc@Hc3%1s*0V%5|fnX6A)j^oeBpwXyKqQ+f=O*@wsaC$SzZf^t52h3X}=|$M&UWgPeoaV;EsbY$N8e8cPleqPIlI)F-U!Yq?V%G_#jci5w`u102rxu?pf*u86C#EEU9F5UG^QfLaLy)TCl5XJ|Bbjn3@yw2osyP!$HNDbE3X$;2M&C1l5nsQot9a}vT25P#m_0`SCp1w6t8wFIkdAyNQ>ag+&4Qp$9`N^hegh&6unOA2K^i8x$EoE01}dv+e&B0iVtuH=2>Jv(7?E%?>JsMzQz!YdU9BKWg5v2C%TYwy1D%`}PZ>5|J6DA%=2qCkVP2OCth?R7*bCr^#w$_akG=Mh@K+IFc-o7QA8Q9L*jfR|)^oe0k%)t<^oje`>U^6~^vtrvGOhqGZ-hvY-t13n3-Oso)va7nxmt>Bct_rwnVkqxh9ji9PC0D3ad7A3qrlL^0j(<cDFYGF=~bb;~dj)l*OHMVG|Si6071qlHaaZD5DtgW`?dDvg1t^iVPSu1z-QXR88&We2k-?FO~j!9DDeTsa?PoLXp8UimVwL|bRT@X;Px5V0<cRkF`Nv8Oc;Xp;In>K9JRiPjai`zXRFr|xt*}0gv*TFCMI?<i?aCd?A2IDx+v7sF>!LGE_ur%<#G&aW!Y_dB+Ms;X2D(?{6vS;k!d~r!1!*C&S5RCVL&mGQqO}=tAiNl*vL>gdK_+^P>mSOnA=uSI4Kl}m|bYOMom@c#XCRoYi0hg<QA<-#}Lrix7pPNcDy%QQ7ROn_3eOP(Nn2ihYC;?Vfp28OpvISwGahL=BC<|1y)%oBh{dxChotGVQ)?p;*JKn6=Zsu%HNy@#>ByQ)m9ISuGA~-<FOn_={F3pd6=zu_EFD2kT$fq)iw{tY@xLatEg$yZ`tsc+k_~5yN47wA+PQm!xO2*shuC&+!JcrfFyLF^{Jq_#hN}>^7Btg@?Js{p94i^!Vm$K0oT-tU`y($^aE3%Ku;dGX+QWF?lm~cNjybGfTO;yLyc|ddH0qd9|ob$;GP~i!P@8{L-AhwiahKf{w2k~ha^|fk*c?Vk#hZLYktBk-p|HXz~%Q%*|^)g17)z_l2fay`rLXyYz1jKsL#uj3T;PEc)iF`SS2mxnz@cVVLBg}woiK$L#R3-}DjHRXJjy89`_T>UkW#%j%t3a5Ac>-d)Xk++!7js~TX}?G8&oQEfk&h1CGXo~Cmf7^w^tBCNld$J-0tdjWw6sc`0i<Vu4J97EJ^^vMh&Zz6V}w8Q684DGnaU3%JD=0>3?yoG*1!fAt56LDe(<VcWb%2{28HSc6mYo~7JCJ?XCS_~s^NqJTY4m*+ao?vTL`gU(t>NkUIpWW8-|B=P3J0YM1hAc)i`Sk${nx8>d{z;LtbWDX*>aOzKA$ENYe-}>i5~=ay|p`Jw=~-nbAR}E#3(()?o0?J{AgQ&!$FsrrxCTWPH|QDa~s5>iYIG)LX<K$v|wn_p)u56ZS2LyE~N($LAqLEOda8IX~5{W+e}(>^1VBFH3GBHZBINB}~3)Y_{A;oDRPFN-jPJ@HG>2T^i5H&FxJbU%BcPyJt-nt12^g|5yk;;H@o`6m7;{!c4jIf|fZ-m;k}%AlOC@PY6yQ$+_%I%;_X0fp)_q+up<{zjdT6hCrj{R&9<BB^rFJ0*3`%;F@2HejCfWB;M?qtuR#MLsnLJf~Qt@5wNlGMlM12dM%%;P7!2!VC`Kg@XALe3@H^T*X$~s7tyO!Tf)jzSKt#XUJ!=_y0F4{f`#>}g_F7%3&*F)7I1dwJESZ1gcv(o8x018?g6jLtt;zVbd8Z<WPn`OdDn$YVKEz1;MC?50NYgy!)<X01Mgw&0iQ3u7*=oh(G7`R5MoE{*$+@K9}u&WCD6`%oCZLudiXpWjcrP3`{JJ9rqe~ho<jgQ3fJ!yc|Nz_D_|+?@DH<&q!Eac)d5i(mY<8W6el>9mXc%P{nCbL+*h03v%JaM;{oT3OF9@tVwMzLEPI)Fic6U`^oo!JE@81NJ3EhvHSQ8vM=HyMOgiv-XbXg7t?C=6tOfi9y+1)Tm5YGc6p3SyOSC(H&-XtlcR?d7wA3sdM_ziAS+KL`(vZpo>p<xBWzE%~h4BKQt{@W~e%A*F;?JwzVvny41<AP_TE_#*7I{ohNngCa2fBS|&IH}2F$B!mv5Ah{G1p@rI#Yd%FE0hmB*ibux#YqQN32Zdb<mrKB_+~Vqpd*dAWCFmlfc*J$VST$=)9ziAEDS%P;k>66h3JFY%Ayj=@qZdg*WD0wupnfhS;E4($UdybJONPd@kV5y+UnH7Y4hZ`!GhuDzSu}QUe&?;DkO9{Gi3v6_@2P8kQ_eWAd6$KrB}g$HLD<h?hHvPg<>o$-#q`5%^kSqk+O(G@L$?Bj>~<1dZ-XXzBz$vve1SE613aqF-_)`;&<E;;N1Ut;XXfXK9Q0)nJ^#>ENM5vrV?zV{2h$k4|OVp9bQyN=Z<1O-EZLRHj-6wm3y<muIZ%bkWA?xLxE}S#Ddz=XNlu)-2$K(V6$PVk?gZUki>7{k^;_@iWc7a!nPi2a9`7MGzI~U_YTe1Mx*0r<h3rm@?k4>hrAYqs{Der4JcY-JAhX2mYyf@vPma+BwgpOp0-+1m|0fW0bN=94b#hoG&8AYI98E^7hFdaXk02V&5i&qB#^4uW>>L<hTuiK!MRSd=v)(2n<iH#!0fRg68w~QF*I8-66h~fne-UG4YNBl=T+ytJ5`CtwElF$5$689;5|Co#uTJ5D2W@)tOiV&4o8C8Gf;qN$N8_mO^_D;A<vk^>^V=uMM|7G8E_5p<x&#IOJ#Hy`i{PhZmT@>T1J|3cM@H89iey^1Z^K#Isg@*%!5z{uJVC8Hfzs!9yQ-FWFQiGSB#GqE`h1UWg8m0d!MXyh<9|d1Q*%q)}>f>_-ec$Cg$G!-cy>U|wMPj|Z$5*EFv~Mq$;4#jS;34dkIZ6NToEkrmQVZbRUzCfmPSs$Szf?o8%E{sC8>W~nRB*?3#@365H?T9{HY@RD-Qd%&ky%+CI;nf0I%@u*^96t#6+{EdAg0ORLCqRtFG&P%XkGHbe~n>MxQ#{;&D7CySjz3&~l_gd#d>YAos*>Og<RY2An0I~N7c@E#D$wPt{4zY(bhcHc?x`>sYdj#=%Mkr1f0Rvb$CO#tqZ2`-Pdo(uvS1@Y!#PlsA&UWaC%F4qD(zaxHHl`T~PP*qZn|DWrPh-+F#m58A7niiKqcP6`b`2#Dz~?J33&H>*veg!Og%{$f*a86?q35)c#fCKxMFAC|ErrJZz!mH|2>X{kfqImSfE9tHIQ&1~VIJqnG({WaZ%ZSl+UjZ?E9L#HX4TipQK@)^V9@L#U!1U|jzU4YWjd;>4-QM8SM?#@g&hTfi1+O0BVoI?<7-|WTx)Q@7Dm_EnhF#X1Y=>jqUD}B3I#+Px^a5Hcn!8uYA_9%Ur&vFLo(oVG8mB^t7K>HBe-h8Hr=xjJ%NTuD#KF}O?(fGS{L+0GK<|utuyonab?iUz6=8y380!IxDhyTz|vblNAIM(1P?y&$qY!co4Ot{U+<ah!*^}tQ%vWZKE}Gt1r;>gNc6z7CBWAO*-YhF=+4UmPFu-^$@3o|AJ!|cjlVrU-6FnEtM4E_&IF7_({~V`hg}bP>KL(@2bokFOm}D+hi7KmA9QAf+`?j6Si!>So&&x)ZM9|h48&J$jAac4&k-hNkNA9A4bq{YS(8`xrAnAs$la!-L^Y`D$}t~TB9?sS3BBP@U^y(=bm<v3mWzn9WZpc2k}%mKcIUfI6LR`}{VAIS^~Jk+mN?sy$9=uHV9hO-)f-O;%8D*Ghk(s;&9@$dY!T~K#BAHFl5{u1orupjeX0X_PM(pfMuQN}$0SIQNLX|gsA2$aEIu`SszYQTFkzR&QRA-~>j{YM;yymAx)QGs+I}C)`G7uWfEX^e99YkYEj;0#Ku!1~G_&pESPm-L=OoGo&#fI5$0@d{^9hL4RmA1!WSe-kVUPH<svRfPmyv4ad2P>*jrzuf>(lC5FYV~DGk`b4Z(+Mnb$+(EN|??`dj{fbtJ*ss!4HKMWcyWpzW6dm@5ZZK8p$RnyA?FHZdb6a(pr&{+Vl`p<|dQ5;M6@HPHh^9=@Ss=tB51yK{$Ha?LC*CYpKQ>!dXKrShe7M$?S0z>KHI?!UpCUC#(tr=BuWd7F=B6D`mc<J|6M?a2zdd7PT;%8C#TZMi3lX+7n>*wMD>b18NH<gJGe6Lxi+|e6-f#wJX-QrPX|=+5jhUJ+U>GNVoEM!1rU*9l(Xp<O>{W+Q+6>DG-)0`z|Y21M%o{9^FXmV3S-H)c6qDYjoB)IdM81P5r_W*2_wGJYc<OVdbbxUJD20J>YW*C_AgPRuk*5)Yh8GYL!f`Ih%yVE{2)i3?0-mYs@+%MVh_N*rUWJ0KRBp6>PA~Vk*01;q&<mwj`8MYf+$yb&SAeETeEZsL#w`H^(KzcHh1s4or3nY7Sw!f_Xh2uwAt<hphUeUxV!dpE3d+s}(Z1i=VT)(Q5M*lnRPz=xC9XcoX8UmQgr}LPKBO`=-8Q^TYO!2b?YfHb}(G3Ct;MomM(`T7@Xe21cDah=dQz4U#Nlaj&uWRTvRkL7|=9%BHR69ysin!xq>@>G6Q`#U&ltNH>&YM*JS|$xFj{ae-qk8=U`$t=ZGy75bj=cg!NND)U`Ev-4Z!au{*36qqB{^$A|OTm>BQt9Xuk+H<XN9{Ol=)fQb;>{Q2L9Qim|b2fON3F2_#1wumx!JolI;SM9>c7}i`K0MgMpI3E~4;p!c96up3?~1@{`+yuCRlxDFhrUyFQc~WUi`klhO_T1K>oE^qUR=RnV=vhF;?tMpTw*Zh8KI-udFtk23mNaZ(6)mb6%X-cWi|0teCNpfIq{`35mu)n0#-x@$+b@?n>IlKIU$*soZhy!wurCgTp0VYqG08cWsmrLut$Q#L2=c2o4i4S_-|~UXS}nH?S$|b`~a&MqL$`TY`Y59fMuINb)SLwqK#udYKu~co66Gz@wu|duiQB#l@<1gEW8Q|O%f0=D#ZQbxWJU9yG6@Z-jA<f0X;g$6Se*X#B$Nb2=biA17f=wZgC(!-;IP7YjBHBvhtW-jdBlxX{b&f)HjGeZBVD+bx<!5<yklmnLUi(nkC;OzG&lwfEb9(>m9_WoXhGxvcXrWYiVd&>U3<XG2y#bjzQrLQ?{0+lsM~gZ9>WfG14@wJ!2p1Rm6!`T(k4LTObGG^Bwl-f@?F@#XHVnF@XWChlQN6SzQ6?nQdX&`x>&c;cJ-7_r)Rc_(OaGV!OJk3$|FuAc&j8fCF(kR|rCV!OB>?eRB43V$)Af1}@9|EHkqPRlxUVG?(y$Cy)my7&vtI)=TVL#OWg9oLLryP#SFStIs!mV>#NjA>^>afJfa}%2=_sa*26aTMkyvPzKX$Z;d)uy&L#^p4~mebES)`x^O0NeBZEOkN8Y(=S*zJi(k78D?WARh!-?{<1m+=Iu>%~wT~#>8lF<67S76x6tqu3oUbB=!}Z4<l{@?R+(KuF<&~H#4A{VHuI@%*mj({=<&@gi*#+743bEpQGEn@W%MZ@yneGYu_*#}JvI#9K`m^pj6%eq#qVwJ}z0_eYuq-U@JScC&ab-_yoeBz%-5lB+tFR|U8!P(Rc{65|=K#K9Vu9yn%QHA@yJKQKXI(hfgKf59`yc^2%(LO!61ES6a~gfH6n{d?c!PEw#ZrU0Ys$sm+R$!?_*!0#gE0z-xUt2`J{q5AnSwh)ZYzRM;aFN>YsSVAfGf|?Yf)}$Em-=X-XqN%eHcgIFZ#Or1QYAUH7(Fc5IiiX+J~ldDL3SG9d0z%q6-}JOzb$#Y&pV_b%ZF^B`{Uq@v+Wc0#NB*nRdaCcmm<lixy_i5AmgdJ>0SIc}fJ91NJMN`ru4)&JJ(Dt>VfUX;e3QbqLm2>ZBwN+;dLBX6_|3JN0<LcGbcfkD`+j?udwU>3Z(0jpGQiCM2gzV|5GmYc4L1um;fxJ*9XIF2X*aZq+4&^}ptNdOYBC5wNmy9YHc`-Y;o;J?mv^<Uq>`YjT7doHllBAFz3rHJu+Z#>{ccT<f56U|y{a>z4dmE7x~`^Tj1?jtvD>bI7(&1)Sm%bpYg`cF5f6(nv6~u%uVUWV?&d{A|@mVM{-V<Wd{sHoh%+FwgdQz~w4n<xp^CZ<c*nI@hfW3$}$*1Y1R@HQ}+2>m5ODWP~^l%Ror(4Qrfhy$9BIuQ3sweS0*!{LH+XkT~BUXDO9qqiEaIQW3e>Q&Lo)R|^I8VLNkWCh1g4zC#q_qaNA^9+^Od7ySQA@@lMpD4z4Z%(n3%zq<FrfkXI9a~dPS;bR$P_>zz&&tY;2lS8n_SjHCBORK`$n9JaQajMQYXPGvL!$rh!9wkI<sNLM8a$FHPmtum%ne|?C$_xb10I|wi1DdR2J!ijCh;XJLQ?-=}$>#m!z#)A4?GbT<_*#|;h*_T}9B1zG9<e_UPGYBVtc*}+@VST?f<O2hfiEz?<8&Ox9XcDF<O+zC6=B0SPDAt0Kzz~0kRlvmV4P>TM||>_D`cITl5j+9X@S#3L!QzdkaBhsm@*4t+Vq?X4WVCiZHWK2m`rX@K&)30bAC`M%!A!o)hA+$n1c6{9U`1x9>O+G>!ER?A$TkzGFXAfTCSF`%tPnI;Tl*V0X`2+^900paaCL5d~c`lP<IfYG7!l@XmjvD(l9tc0P=LXw4~?8`tcO2mSsGzlTc-1ueZcYsd>O<*YyO%=^|pziYg|&9+9?)&)H(O?9M&5(Kw-A!04<t0eJ=YYw%?*G3AiiRVKnaS8zaM4<Qf&&SiOqjnl<d4PJmC%Iu%*_whMfoPf$8ND_z~BpFM$cy5>)!1h%V^T^QmV-6N*w+Ou&@No{F1+y>Z35fGW#7u9pFPGchj5rXV+l>gPB{|6OGR?bEI|t5kpsD#PH7X~(`3fz>E2&W$!uK($vL9sx`SFOaWtkHERng2xkFpO==a%|dv>e|q9`elbOl>B|_SQbsTCi~!hjhk<H_53XT|ph8T2jp(VM|ha4&ZAhE(RwAo+!3=T={g&)$wC;goGd218$C-1(Jq?Kdw-6h*OP|Q3Adk?`koX3iT$&PVBJx6A)j^GO=_Vq7z#<r_F3m0+!buK*1~_R@mORBgAU$!DjajEF^i3r$^w$Dq!(e)lmZ6c3^cEwt)-b@qn*onE;q~*x0HuhW#c!Pvc2LN(Y26*;8g#0PWtfIIHB~k7fd3lX&S+qf+7XrYnBhI$FM!_=M1;7cJ~rUJL8y-H5vb@T(Dbrm4k@hc{T14FMGT9Q0Cc1n5x?1n*HCyAV|f(^_<81Z$5sH2QcvV7q8x&kmW+3Uui{Fr6<%WVoa#5f*It3d9_?-ex^Zu53Kns%IOeG~w13)Kk|~Vb`_VD1}#E9uGKO1RR1-9KTm~U3>}nJf;#FC?PgMR4;@dDi$ck={qNck0sTHYqMv>sY6$QbmnZaH}yxGjVJ8kd~r#$&l#I{6ia(AeNLPr#xBQG>Tp~wtxQAm7#FmwV&RfR7xP%bP)ORsTAi)R;S_rf62=pjbh!vv1d>le%DZmGM<&3(n)CuKU=1v@tTLg0DV-*Jo0aZ4)X#j=B-rLy^%3qHY69P@0&zLi9t-%hvP?#FI|>r8p&i)4z6vA1y3h5ngw1DFZ}D=!?#vaVXCgBczYnVRu!lBREW=~4d%}k-(<RCS$jOIfmWtSp<PpbNt2wIC%2`mIJu&BM2nqsbm&NK7@p09H?Ns42dpcU^6a<FBk+Al5R(p%s+cm@pa4G6BXnR``5YGNml6CBw=>nwaQKJ<B%*Vm*NTm(9NQ49h>zf_WThbNhaCNCK&`0YDh{Hu2<2yN=(Ak}|XE@(GNv+uOD~>oSJOoxT@58YHCM<|}(ID7YW&hNw-RUBMv{)9W>9P#?8HlgixTLJ`A1UuoUc&h>v6s%-^4jtueUK`{S>(VRya$6w#X4pS|KvDMiZda{8o6be13Mw7Cm@!KHjW^vil4$`u|48+o;e?CDiKtUgMoU<vov<vhW4IV$a8QSXbTNg$A)QMD`HtYw#!P0ul*T_FWNY=;#B-m-MdFz&iBXGnjW!FB7^>bWhX=_mT$v?=iFcHae-#b86l@Rtoc6T>ceYhr}8Ht)~kq%22SQHE^Ny_g1x>Y*qKy-x9e40Y6{_*V&UZCT<m?icmboe;A-!=^7bcoyMtSAVLkz|U0l`4(^W&Gx;v}-97<th-qm*4nZtKK+Q?AaWz+^Dr!XZXT=Q^S5V0IlVlzvb<&bxes5{*tP8V$q*1%b$!XvgV;`50>cC5k!2K+cS^X&~p29gE9;heH#)7LR9vI_?^(ToeP2NG60tlS=uNxVUPEz88B9#ec4BrER-2qf0I!MvBuQ}J4klDh%%gRL8|Urh%Hez#WUlCA;Uc9ax`2~?_<>Y-@Y6HI(9=fV-H@0-g@^kEP9Jg_>$e4d?5L4`*F#Tv6H=dMiNjN}DZ7@OnSeTbtc7vZeip^lDLevb#N7cGq6@Vv^Q&UY+)J`R8}t7&rs{<)RXqYK$4JBM*LWdqB^EAhUyJeqT1#(|#=kH!YpL-h%OFIt$b2|_u}G2I?;Id`SB*{zUJL$F0!n)jzl$w4Mu6vDG|CR*oU-RY;WUs7!Nr)1aD6WE7cv~U0r1?Qq*+X42k?nE+e$Z39v!dW9Y_0gilTZ$PHwAVO!>7y@vZfPz;S*mN`ohrw%KOS(p2v~vu3MYDP&wKFKoJSZce2}tIxGt;leQyTWq{mv>Zhe4UB2<I3W>u&$jo{S*dR?L9=XwJ7$QPHi6pnkt^C2d0!;(K8_b4|bo2%yq=m9WT>BI6whjk5ESQkW9hQy#`V0V2l3BHR1XQ3Ly;{lh8fZ1>~dv;27cXaW|Y0c_6&`+@@pck424w8jpQg-JnAXZJL_mLz1Ad}m1i61UI*i<Y9|KL6Rd6hl%FuQ=v1N!Krx+q)kmE%*=7oU}LVKXD!nTy?Oa?GjhE6>8YsnuH^I^sX{C6w%A`I5?>e8?6&884x3Yp3LVXMT-kp|jd0a2N&XE98h{?Z<*pnPG_z*Eyt`cQt)S&<xfy6Mx!#eRI9~2JyuVMD`xO5~LQ^*=Hcm6d*%@Bjz=D9p17-d<bQ%5}{goJ+KvaqV8Zf0TSQk1g*|?@EQ&V{2as=ZR~krKH{6Oz4tag?IIVAjn)w7L}5dGl|X~l23ZC+n`2*&i8kS(aj(hn^TGV!o0h`QjQRw`a@EGhHmndCS#6K_+*gi6__VNJ%NS7whAvRV$%6wqXzqo*?(yR$Cx(?l#$1&n(RdZ7KgGs!)yCN|+l!wdTXibu*;o)Q$qIXw$O`P87FuH8rN#t)%5^yj4S{5EbfWK}_LbSKm=ieXaPA3+FJ>Sz0+xpNT_X23KJy+ZZ1|@}c`{e_Yhtnb$|hqofw|5UJF|+sB?xv@t=aP6NG^}mN2~S(#1}IVIcUm;H5q*LTc&sJX`6fSS^F_`yh3qj4mBLBLJWY&se?N%i3Mw+C+u)iXAhZ^>IlidpI`rI#OWep5q96gqssPp4K~iN#-J_-F;abLt{r1xSA&hSZ#)fIfmQm^th&^C^F18{+T#j{Q((CH8Hg{gYKg%+USKS?CASjJJx>Q*?*MmoxdBCm|IL+49Tw%agb`K`Y!T_%P7SMhHs;x|Yw`%<^zn!<=3EjluxIwmDtE~3`8qdikt54lICy1o{JL9gfEjCug<Yy3LLts&OsLYM7RJM`BXk7_^6~(^wgr62#LE8J(B&H3-f^94nO22s9My4vsY+$VYF;315H#?8B~Cbh2O1Bi6(xf%GY*K%+C<v>K_(AId@;)eDGm}55mJlpO?)1m6cdY?x?&GFby%s{Dx^<rAYC?xLa|`UCt(F!n?vIJ@n^gN?rPU3@Q;gGCic$bjED&0wO6R;+ATjKqE2rByFfEq)L9U4Yp<N16ed{A^bA~h18tID#_C#i3)?*w9Zvv!)xs&U#GOrh;vTR&=Mj06K*Gumai>}5jAjH}IHlwVJNh6D*;;8~4SSfpXfc-mfS<MS48V5P!X>f03~PI25BQXWkic|Vj{%!9%}De5*^MnlSl8o(4HLm6SytTzuc9PQSK$4t7Mu9T1HPDpNTn2Zpim8AzlYCxL=)Btrwo3aj|Sdu^u?as1OMaL(#5Mv9pq!d_Qrnfj)Rq3>8?iC9t-&MIyEyEZID~0v3X_ZUV!pXk@KIGgOGUi+P#(afs53|<o%vTxQ9J-k}T;(Ky-Zmk{m>VreI5Qyy+140r6a;&(<X^9#hDyfYK$iT)^@m;Hq|Z#%L@IS)Id-JJz7Z*rE7A_dyQj?eXCj@wFU83GlBh;Kk3mhuF^dso*OXG}{o>$%!gFj#&6Jk8lP@-rHb5lc-^)4q}&E8PIeRJ%{T(1Mx*0Ym$;VJ}Jr`@%dIlO<90ot!b;r*aqCc?`-?5wZ;U<YqoUMyD}>Q+k;L`CoGQWv*afrma8@fgU{3+abNcVNpo7&eoCoe8h+KrOX6H1BbM2Ck$%-N$R>oM1^lkYqfK5fGuMs}hVl%=7i|n}>SE?m#NJcNtIkX+E40OS&?CaEV8$Gx$g=2_#Qd_+ghQJ_c^n6@7`)aJNE_uC*k|lxy^1)hcfuQF_g3{evxeYbQ*_F-X&)0#dU=I70sZ6jhU($8`kV}oftSg_fSjAsL2EVFXV};-u4=A22&|aBZi$banckSbWQ25~b80cSA@Ex=N8oR@_0b@Ppwwm;3E`OKSIau42<2R#v5(V5#4#P!J;$8xJ>v6pEbtf5b1Yi+tZC5-r@kT}$t;`^>^*`MN8w?cw5p}|!I3P8eZ7@5<r#=Cu4+iNV>SiU<$hJ?{OY`k{i{gh;PQZNWRTd^YiNUGZ6R7`Vq3=*mIRRf#e!7c%*(;I9-n|XUqsA1WQ9{#QrYL3&b_GMd`+74uAzd}TTc!AR)hLkb%J%Q1#xCc+i-XX4UC>mxz-xJwnv<y-XOk~bzzAMOPNxRKJEG8t4SPf!MM}cY|86_3KI?y#N(Pd12(kCO3hJQM&O&C*OMHxv%$6OvOWj!B@<_k(PlAp+zS{v54(j==2A}JAjR=2N5{&Q%yGq~fo+BbK9VA@GH1<U&V~qmB*#|_Yd*nMU(33{#EBx?$LM75x6XB^ShkH}r%y?%XGh2E&G#x{Ocg5)(J`_om9gTWFJlf)UF*`NzP%sBEnvL}*yHgLkR5cn-vch^Hi?#f#iBJRyACEj@!y^WYaKr!&R$?iF5X!NxG3ADbN<M5jt67IJsz-K+{7MkDPRFYx9&HwxpOycxZVaXF*KHezs!%t<~?nBY~~Io2LIF(?_s24hG#jtPh0Dd?lzvVq|-&fA+TE7c?Qxw;B&dWxZ&Fj8J4$PTlJ|8{0>P0k{MH<Y|NwsW;I?u(aA1VIk1K+`M0-|y9JytE@`&G1o35s-hL0CD==Xu?Hn`jV9VN9WJ{OiDkpH{0p7ve0v*g6(on58fjsFEF|S6%?C^v=TrL6@b;=1d=}xLx;<>?lLxh1BY5^N~I;-F!tZL#QUTo7*ATTChdSG3rKtpx*=s<+%Y#jbzdihytrp(&ITjah76lRfxXWM%(iBHMcd{z@1DD4t<=3?UuLuhqwUs(_z@zBBf7Y`Gfy?`~l=>L4ZXt%V)TY9~;I0FObW>O*UW;e4b#;f_<Ek-sui(_zfJA`c<a~OgFCuy>v!q+$va~i38UKze5&F(xer@ArUbnLPRd}k|R)g-^cn~L|!E>-}y$NP~6LvMZF&#U^f+XAZN$rZ9xjeQ;5{>k-GtIE6V-3t?le;)I;d&?XKo&D`wR-eFiIar4JaQm#5ANrPWANby~02|spa1mhzRM<5rJs$Yn*vOIpMot@KS9R=Z(1jTWJ3^8wR(MeZJ8D!s%Nb{D4y)KUEo%=oJsxmymjIK*!aso%!iVhvzlx!Gve`ED93o`}W5NbwhsRiQIiS}bGw-Ct6(IyhZyEnl7;tSSdjjBV7KT&iMTQ*GrUA@*z$cb8r|}k!@o3dZ2Sz<A5a7_*fC2(G9FL^X0gJ~toT8gXmli|RIvx*LE?StwGO_<OZQ6Cd2dwArmDrTv3J^75!7=n$6I;EINpQ4tSA1BCHc&xcs?2Wb1htyH$>1eF0q{i&Cs->Wnk9d451&GrN=*&R8VYu5ZB3Y*2I3*1<uOa|;-TXvv@Q$V7C1B2ZtS2XCT}Zm+XL2%7Cwpy7=-`--oCXtvfIe=uWb19Si<}9QKPYECRVm*rSYc?#|=EYIi^Sk$(E&=*#Exg6xokrp^CUwm+fb(n|*N-NMxP_5}CVZss{qUtXpMS#xRAFnsPdIUS9^5fd>gRuxGmW#CLWY=Bx7Nz4IY7TMsfc0LtwJ9xkw!aB)fvjI`yWZG$jVD>e2i{_VWVjPG_Nt9F1~M*-FsrO`f&k-InX-7i6_@zZ|o^+3Ip5iE)3r8?}L{<NReR-lze{JQXpM1@xfN2E1-iPi1uu?gv!F*U*(gxORz4gnuER$dG=f=RT@s3mE(W5D}+x4}562%er0<~syzET|V-)wx7I@fSQu_OhF9B|EpvT6?T2ipnClc6))<N`Yad0z2}`pxjvCxc>qP0tLx-6)m@hfeXuKf`PDQM`js#(F9K%bL(`<Oz;v-$C7$3mpySG3w+%Fjs*sISS(f}Q^P%vZMt7^PHL4*HH8g2R0@cqQgRjKGI!}352<90?39VXO7d-vVxt3?YE^QM+Y4;g2@Jq2Ib`smvAqa#zswC{WCd?4eC{lNuIY$mR*IKD6%L23B&!VY$;mtL%MO)*GAI$6w)qWI`nWp^ZeVj*?L}y=u=Hb%)^BHX=8|{d1_q84F+8hE@nBUQF+Oi&*=O95Ga#aa>Gme@mcrrFQH(){O+c%K6}hxruzih~Y;G3y?iJcTXdaOS&HPiL^<laL0tjtl{3@WsP(94<3HuAsnjMvdm8307k3d_gwgPQfqI!|sVRnvUfvd=P2s*Hoh-7RM2I_%Ptnyz4v>xiTiH93e@wF8bfQ4r<*&%4XnR*!Lg<6ck_L{REj*a;aHlkwrwqW@N3ekrgf_Cz&fF8~?R9*N(&@8{knltRR9mk;ER-io~$OW^Y<m^ndW$7Vk7!?Ul$F!2e1Y&@;emnIz33@csPylTX!UnKH%cAJoFwJnJ9{NRw*V&*ooQrY7ExV>@axy>*@es6D?7xX9nE4p$P(AQ_+ccqk9kd*(M;NGwW;<diwGIm5uo{4VS)2S4&<4M-3p@s(JfAn3FeHb{YJZ3o5xryTzc)6z@dWR`)^?das6}rjC&jLeY@SoWr)8_DNmWHMV23Uw@L|LTV1z~$?TZzv<_iyJUJ5*EF1>OC$ytLy1f!%otY(JrPwD+$l$)*66xm|6<l%B5o@Sb+wTDTIPs<gy0`0LQ<Ps3oDfNnKfl3}=#p*}Ro@)5mAogc`y<eY330GO@Ie7#fGHKnrZ>?L_a!8^2*nHDXc0QibnbrAiQBAcX5L-4=E>kVD2=-oq+|D4He@$R_5NPQrJ+teWy5r;F;;@L&e*d^?T8)A)WlU2D>JmaJt9S{nJ*xsI7AUQ?#h44GvlY*5VytlMk(Fe(7ubmCRtOBzZ+LGPr8&G%rNC~#$fR*i!YuB}cqn6hfpT=#6jS&ew#CLqDF|1Es9md=4HF<-$*ghROG?`djQGW@5LmP1ghp%$W2(mj+x>c?x)-)nklKV?Rm(h>@1YuJlh>MWmf@I1azRv<HHneOLn=FHwkhsXfu)qzx&_u5c5b~&8?axc*sDg1K_zprBSbZOE9_;mP-hq@$LD^j+sqrhT$JgVd$+PajThb1KS<$XXZbB`a||Ufy@nnMyh^1(YMDQ)*hEebsNGIr^P;1B&Jr%L7a>*8K_=O3()gz=b*m*}y=#{&H=uZ7;4BM^IaPIOUA=+8t5n)BXr$BNizs_U;C%wnu~bquU5erw#$84<f{yO7Q9*npt6Pe!_~H-o0YZfgB~Q#2Z+3$fW=^+Q9H^m=uc)+F@laqNqeJ-S5hV={Ss<|5@95q@aB6I}U}p+hqhS-+S}l8Oz(n&|U5ISW<}ts?umx9YDro^C-fc<S3w&IqhXTWc8^b$Cc6}MH@IKLz8J|JC&>OQ*oGgICw;mpL8EcAF^%Z})Nhlf=o<}UvGXbJCwnFaP3w&IqhXO~Qq2Yg^i-)~>cPlLRtaJlG5v;7BMN7Np5=FuM_FjCqRk7q0y>yoB9@<$(t5s(*OgfErQ5Opgr4(WDhRsdRP-)3KMc!~>xs(_RtoM@!*e~4f`aBk^5}X?NRtylh7BEy0tdu(QL@a9>z!9<fB_g!Ud&*+k_5!a{X~_`H^Wu(=%7+5)yQOMfsM>Y*O>r>IT~=KKTbMdn&Lr?p$<!)$Z(R_lB>qVDRbr`=h;Jb9I+d18v;(CEy|i&`wDv2vXULO<DlEnu1K4seGP{PLqVt&t3-LNOqeumg&cVL9+F4?OwN${fFSpWG!YwS+A9<EabA26+v=G6KS9t%GWp9~%Vq|JfVcV8icWlk@TDt4f3p71wCgn2IuO`sV98_a7J|@C%FYrp0_K30!`|T=3cw>S0j8<x?HVYL69YutstAx&q>|8F@cL=I=ak68%waQf%khoqz!CZG4uIt=44&Q(JLHXM2S!-X4$>O=j8UNIZV9-?~Xa}yj-$z~Q5_-}I0<(pQbEzS2ET)4@;}eFp#1a0nsg(hxZme$wA63}hR;bOyJpN*3ET&Z+TXxs?!HmV+ZypkM9Z?!>Pi2RO%6id?bq!ro&6Nrln@fj|M1lC1wc%@airHV7p0=5oD_7I96O*>A#}>z8?(Nd3n*!}+aVA6rqA6ExhiT3U!EJ-6u)?ev&-|upLV}Tkg--aqDcGlSD>3!j)pU`6;vCjvEatxT1wFQAm(&(AXcJ5h!XTD?k%7k6^SHZ6#ChP~ft_M@^=1<+mE-aKW@4^g&4^zBC;W^Ui@E=<tnQMLuth88B{#%%d{+h@1p%40u3~Z3lx(2eEohrd3apN<LiHwYwwh+8n7dcqtWr5ht)`f2zuJIgKcc9Lgo^fVpu8}jT}D1^E}2;lJx1RUzMGm6ytBYygX4{CI#TpzCdjT-T4z0i67XQ*%~;I6qjT#DduxSkrRlXnH}OMF#hx`nco<$NvdqynNakRBQ(=|^@2e5i_Op-Q4#e~;#q?Z$Bba?{$71eTTAxzbJs09lYD$@Xxk3~j6dATi>aJz;t@Mz5V#iE{u*OJGU=8o-&wjXmDCSC~^}8mnEQ~0RtmdAjHKE4bL@ZB4w@AqhS^OsjNM)q-pnlDR>=jdsK)?ll=xSx(8&=NSO3biQOr~x~AE28`jK$n9+!8cMlQk?qV^hspyIcc%MKePuF<A#Bk8gLQ5T2zdz>AY;-6jkB+cy&PI6E*0XD*adu#u-`U2ZuhLHiH!jYu{}K05D7xQ5Bee0!cHlkNn}HR!EPZ2!&rvk^f%{0(HS2-30Wc|$4JEoM;c^g{zNWCv=$%41X2ilkVj9j>A|1TEOvus2$;_W<~{MrhKTti5~CS(XSa8l11}9^h}~PmX)d@nTBLV9GNmAPl6mW<MR%C&0!Z@*3aL-at1Ed`K?5ajAURqf-`49mI;d?0d-YRUrA8kZ|@x&X-b}l`0FB1Zp9qJUk}csqB6w1(08se?b7^obuW0tPyd62IywB^+_7nqRvu>N=6Gq>|0Ddw3e+ic`Gw()~+QpKh!R7K8&S&(NduVzAq@eJ7!fVb}F`=`Hsx>1Rub6nqt*?(-FDb3I%2>HPLJ{C2S<6UAdNucb?J)Y@4z9*)RB(e3LAg+e)wra+;(dS799p10!TSh(L=Cb{3{MW2b5a-%#XG9Ej~^F4M1+64H?Wu$<Qsjop7iC;2W4AsG0QV(qUCLWGDUB^4XkBKs*zjX)dWdMqKfEJZ{dX5etxDP|)n!%B_Sd^ZC_%5o56DdT?UcZ82Zikz}bF0+hFv>lYFsuFzn)@7(P;!ebxCVM`zudu$Xc%`xTx8enHrIZG?KMMRis3Vcdez$j%Z4}v8=TlBS+YFVLEm_M0qF8gqyn&=wr+O4xY4Cc}mFU*gB+?e1WG)X>?_P);@&g`AdFYl_W7V}UT#6Do!+2VS_^aj22XHZAHd#y6h7xwiUZT5Fo0L5_1$vJV#wPfzoY!XwoRD<<Bv<e-ZnUsFCusN%V0?hE?>rH4#VQ$JHT)ecU+N(6-XeIB&ZMSFMx+Lpn`C62=&Hc@szS)=M0`3jJe2fr|Ma`ND`NV;|MR<ta(hPvclWpd)e05#c@o+$>G}iyD(B#vyWj8!?bkc}M61hZcK{wLbZm|-3{)sJq{f3F(9u$)NQIUIW+rD}z-r(KGW}|R!}Ba{fRCo~_#s_y`pJjK^!NeN{qE=VSl;gz_NbKa<ihn`p5p3nm*wi_>Ty|)32e1VCTfd)28&{`t&&QJdXx1QCer&Fp@6O=)3FaVs~N!QTcZkV0GB=xc!N(~AaH8;xAnK1^z&7DI3~1V`4mtEp(U&dcsQ7h>{uL+@Cm-a*{9<WlZ)+ahS!5Kg)N>9gveqb^ah{2MCcFo>hYMgs>uR&ipZmw44(nYgP5u!ez8=`l-cc2c{XOMyyADFIp+fRBK*lN;p?Te8+`HtX-j{1OxEnJNmbV3EGa3|Ibe(NTM^U%Dv6NGB~f^#VrsRrMB&+FDd0~-cB7Tu;FA}~+HQV1x~`beXpHNym&VtUy@1)QEjf0Tfu9hmmI`{;ikG2aGpgEaN0>$5A@gWmFaP8PvcA81c!XI$DlgofhMIxf!mPlk!r6OYBFonrD5M8ZM;Hd4o_vQrRVgtNE8u>r)i^R$8+`Htd9T~MrQBX$Up-vi-W=EHN}FOy^em4oOJWuhLfi)WYwPZ|TQwzi?`;!)#d5AW!p#Qop*qy)i$8gZ)VJmK=iA2<BHPqK*7<TaNEVvcB$Y<==yKNVEh1SBj2+5@Z#97e@rFS)c2NQ~EF+(E`6n+B`M#Cg`+9YA)NFyW8c`bGEmYPAki0diCGD~ms_2p}UxcYnBdY1W%A&QdpijVRLe~R{H~8cw65r<AM=19VIAuBNnW9&%q!M(%1}hCTl2>I+8C4mGzy(<lAj|4IegZoa0RX53J4P6x>&Sv_@W~6rKEW)d0HcGesLp}r_Zmu+(g!fyqM@3I+Q1f?^d&djBg=3CdoxmXpwGK<fG=g;;FFigilC}~xNZ-}{gbV%Qxjc7C<;$ldy9w;G4+7p_;L%Je^;eDHk(~gvW8Gif%`;kH?-H6fASKE;hlayDsJydi^%KGC@QNbn;HxY=ObuKB>GZ0hd2(@kIa~D{opiN=OQ!B%nroe;FA}K`{AK3Q!c6kC#$NPtl3MXX4ClU%15{tWvu2EjElJ@20nrP027v`Fn0+)RgNUz;FA|fzWX))+WTV?2e2N4AXQ)&<qGEkDilj_7#hAs;LnOytl}Xm!d%%K*Acu?I|MvwXs<W;<Qj>eV*OK*u#7&yBig1VSYBos{oV_l#_pjxQ`uoKRfAv6PIvq#1^AktoN&&|krUqFlWRm=_cY>jvd<`9OfIo22(xf(j5<o|lVuxW=0}ti5!kura!ZX>OJiu>iqIhlh+?<Hc=6&-ZZj97ocbW6IyM(x6kVm2j>X9`4=NDrYM^bNnbnaOcR65fyK5>|fj}X_#UgO1Ii=lQ`pdc4;FFu_#ldT=Q+k2FlB~?o+n7Z!wusbBkgYnV79a-fiS5Ky&N&ABDZ8Z^{J16G3}zH<Zt%%1=3-a2kL?1?A~lp#Kivg?F2yl$_a@ltg{-U+QFwgk*l(kE@GdJXeuc2P3d>Vq{Gd*(lZe4Yb!-+kG8h|ta?ND?^!}<{lcxVK9u<BIr|@%oc)#opSC*$~(PH5hf(nb)Y=HL7e_!1VXConYM!bQQ@w_Gjzf|n(VR_PpZ7n-kxwQraRJk1C;qc!Es!}>%=c&;)+2E6x%|@!}?(yoEw!FLhu>2$ay?ygv54SgC@1dMmIU=w~ju*knW5JrSJl|zYzs&LpS?~g@SJs5mkSf6kW>$)BBks4sC$|>==I+0T((`JNbz>xZg*k*Ht;NoQaD`cMu(BSJ2A>(Q@v-Uf0D@%!jO!+~*hX7ngHLWG{lkZQMpm4K<Lh4$PbId-Q;vligus3TXl<;8j|-jeY<y1SwF#k`^&mEe=Si}%LRK14!plGT1~YI>1$dC=5Kl|6cDOa!1Xc+|wY#be?~mc?l4zFAL}GAF@U5KBMtLvV(;Kvx6R^Q2x1tP(4?Ip$hQcap$-zT409VYLNbuW5vaolS2Bbc+PP*wHKHoCq$;&EY%N<LsM#`|kCpVjmgO>rP<|4A-d2}IKE!pbSs-9XE0fD>o4j?5@&!uUeEpKJY2>CQ$(W@egNu$VNgHN8Ai-&T5b@%wN7b`tHwmTn}yDRv{$M?7QSC2;zZ6!NeAu<J*@7626sq=hw%5J9!%1xDs>I_|%iIolAT*DrhMZna9@eGeWF8|~jd7s=rq<+3t+L`|47j^Vd3v=8w_<M!%1xfRaRiS`3)S!yZ7R0|LU@gu$137$SacFQX?@HIhL#@j{xpIYfGSbiWt6v|X_ebrVF-#%eoey{AgMd*AiEmL{bcR(0RB@SYci0XqS5;t(`Lq&lTBR_&KiuGxYoz^jE&NgJyQ`xI9Trv=Y&`hltM?t2mpT1xz|Q;;6JUP}tdX)zsR=0qTb3{oRKvJ?IeFmKF8}1pr9GrE$F?r0rbv7sC}c{&38qyed#Jc>5r>q*NX<D573;Y&{Zzr{MsTxAYC77wmw$4lv=s8AzwUQhVRf%>j~+;;u4UG`@+D7qCg-NXv+!%JXlfj`pj1vE9EFSNzBY+fXxc?%BqH;X$QyierO4N}1pxZ>?LU_L^c#%zeR{m=SFIjB%_>De*FuNm3f>nUnA^;Hcv<;fmyU*zG>8~-NNiUhdly)ffDjDv_$cXNgHNuM`o7f<g;G5)_Q@-89~nN{T9_2xu>Xwe3iF>Ff`^EyPX;VO!+|Q3EQ=Un1J;1(1L3%JVRVRb`6pLOe3!27zYzHS?RCBVa8zVWYgRE<?_y210-O*CsbF5E0dvxPw5C(xqotA!_9N@>We})LwREFJ-r$obM1Ft!b6Xk{d~QnH7ySKi4_DN2=6XCY^szWR#uC|0ov*u_FYpne8-z@)Dg1=*4m+)8Yn)KpCL`J0j_)klQa3+!yEyR1mw)o5*nj({Pb<t6re{&Vd3S}Md%VBOADDu*pO3Zcv-zUBg;6~I`1r3;aT&jRG4gj1SY9t&UAMhbGhbwkaqO#iH@ElgWpS#*+W%AI>bY@${KI$u@~1z1^K*SMtWwsVHLjT(_ou)7^~dl3u>ACI-{H@G`s<&5dO6)XoHyTgZv17r`wh|T`?f6K9%Y>6?l;iwo8N0m_E`?fBq?hS3l8zACKxf4RSw?avP#k}sct345o>w{9=5{~c#e0|?EN!_7uUlZ@|@H7tOCy*;<GC3n)P}+#J5ZFS&#1sGkFChEA1Tv$x;vI$RzH}&U%o?xx{Il(EP(vlFvA!(0oxD$2iqlIB$Px_cvGX-ajG^U-T>Bz@B4}BXnS0Y{1Oy#jz@$hwg}{eq{=+6GxVswFI%7Ll{q?ISb^NK)tri`WQwP5wsX@kEo+Q3*+eE;kC7f;XbS#r-S7?b}1yLYXlK9?B*bzJ|EckVQx^yZpMk6fO7HKz!#z%4Tbmh(#P{CzzH{VaTxrC6vt!SJ;m_nE=D*m#>MgN5i!0zaXyrU*K}t|GU-@>q+GXj^Wknu_vJkSeLVd<MB{l5b69uH#fUHuQ_c!q2hRi~?5^>%hU*JFS2w@3o6kw3`ve)`^#BMKUb8+J8yk#(u=cK<2Xg!K9RdVI2hZ093pdelk$f1GM`bN`+H(<i*8TvF#s5n^4X3Av#{~ecYGQ`v;_YCC;(1hBig_4UH=qqOixjLrENRB4J~l?7_>yl_EXNq(roo&#0@}k8eK^Y^$P?V^;^UuvSzbBY+1Gz%^;zPaAUPMG>%0`_25}}FDAlE2B?O!gk8q*hAIgJo9jdKj624<I3piJMWd8&|tt+?p@6rtiy}NG@P}-+m^z=SzFvV87fsH{JhEPJX>scHWZXhV()Vu<}Ah!oFAip>(I6Y-p3Jc_QC}_)k(&7!fXs2ugJTq(X$%a4ZwwhgAM!q5S+4gK(YV7EmU&wIkuxf9Woe5`&a>939d``75%88T4J>?Kuowq6{ywAm_j4wrbgpyOmOM)M}dIyi;4n?t64XR|%h%&F_pP@XZCVKnNhd_*1CY}Xk-UK|{U0=QK&!MJ+y5V532r7)**`u*F5^e>QWB05t>X8kO<g~Wn4PFS(3b11+pg<?6?4`G?hoS^=o+xa3Nt0?>#pZ}8{=}wf)yu+8seIxfMDrnrsCu!r8q+kLvE)-sTLrd|XOrq`*~g9Lf`iN>QC|42Pl>eq+G?X7h!e4iecaV8cSpntVwI8%;0z;B!vZvih!6{dh6!icU382{s}qQrghubK8@zB~jqe<bwQLuTSTP0`KXDa4BWBlF7u#FS8ioP}ELfFB5~(j~>__V~AhY4HX&Iw?j2mDRq6nkP@a(30TpZO9+|&mC$$FBYcMwVl!&fxXI@gS1u#!w_*c2`2pg`M<Gmc4TMyruHW(jU-zrx1VAz4FQawvxl>}|`3?(9T(C<i#AIYHJMmW30}w_ZIu-=cFJ+Rucb-hyMclvG)G{GLy)HX~Rd%e!6*OxRHG{Z6-bCYr|a_`<OF#i0H+c5(15WbAgQtp^h6lPC5HB*f=f`FyMNrc#Nzu{UaHy9|KtYUWE#qay~fi4z!nv5AKu+3Jx*;W!xy;;_ymzsw{<W3BNbj6>PrP8<?w$lgUV%`%6LP1j2kEF3Q+CO$I1Q#ezY(a6FLyW-3cnJ++uW4DZf5E1P8z7=j3Z2ynTGguW9tvsx^D_{W-{D8~pAz@{ou2ZK4*zfE=*CRGw;gf_AMF~YfK^we;slH}-X;X4dh=W@$yh3A9c*n+#BWDrC64eR)QY;2~C<zOX;!hxw^25dPBI*-+CbJnP3+ZCFx8}3YEfj@dre(oOh9UIYdrrcupjgW&J0VpQE#=T;t7A#-+dtBMT~fYIpC3N%M-tYXfiz-w_rTuAhuxl^q|s&tpZIY9%N5M(j?*xhP(zL-^m!CKtOxSU^?>BN0TLL#^N`FRY#m8-dKu**9zO@jDW`dHn$s78?1-XYYP+L<xhYreVacuELY~K89}nBW9a2|K2Nw-92!kFSh_j*H2?L;QGctp!1s-T(UnBgt!T@UO(Zb)d!7)vpHL_}B`>w%2b1=_*jJ&%7--X!=257&2c@6#_hoShlF8p3Df4RSUx1&2hefRzDX~Lqz&vy?$w!Zvly1L%I;`-_8=EK7+c*Heq$wNuCEk899!sX9@`SX8#_tQ^{?1tsJ%*UE1AFt+9;nC}hx%-_02ZkN^a`KPhQzLwS7N7crFY2UHP3-{R(@|_aL?~QP=2e6dGx+Z}<-^Yze?*8h(2F)F5dQi0KmPsY^tE6TD~?aY3vAFJCg7<Nys#3U4lzcU>B-e)uUo|5uY=QT!QI?0{NhV|*lxV*khAy@)d@9$&#c9V0dMb@+nej(UP8>t^di&j2JtMK>tBQD#ZdjEnB5>|dD^`uO4p>HRzJtiOJNG$;r?9>534J5k#Zhhq+6MS_fspkH}%I4H@n%>?i_d)9Mi=#4-Z>C&cIV^ZOa&5LFkymtma7vZaoEVV47Ee`?xb|t+8npXE(30bfPo(4%c?|<iVc@Xr7&3TW<o$@2l|S*l&dO)0cer!nQn*5Y$wKDTJ4BgU<*(=ud?QnfJYH=^kH2s3zy|FMr)f<~|`av8#^oU{>{%3~mnB%*-9f)ss`KzOjO>SfgLx6#9Iv`{6cK@lE)3e|Jcm!9!=au4DHU^VTTkH|p1yDyU?`Qp@>G5(4kTCZOtbq5gAwOyV2q?Mtl2H;Z_5-ktb>xFEbeR($}~B}VbitbpoaA>SP8OPtNw$kHw=aJn#If%Nag2&bFU)SGt_Q~Io`{);(fn*|@&?0q>w6}Q70mp^{@!w*Y}%*e529;h;`bp7T)?ct<q-&=@zo<XuGr*vNt>+_^GnW7j)T1S9t;l)HCcsbDUX-=PTs#vi2ZqD*+$^I|;>!A#vEx&2WL^B=uvs!Xg;Vq#)&*M|%8boPL^m)sqrJLOC0}gVLWrFuMTFh^FErK`Jy*<{!hPP}Dr2DkR*NXQM@+)F}-tdTP`J8wKP@!h^^CF-xHhf4a7iFg{D0{TAe)=2Ye6i#ifm%(et~f)BQop|B26Xga)79hm*Dc+ro6-oAZQRb;PQgCyd(ft8geYs66Q7uz1(wx!E&=N*uj<PD;b{=q`e)88I|5z;w(`=|>glsU<%F^GP+5%e_IeW)aFJyt=6OEr4H$V2)C&~glR?cbYj4FoTEj!kbI@L@0itN<oa`$mmf53IP&Z-FUrcKaZP)Q`1&J2I&gtuqxB0`v<G<p+TNnXWyzJS|pAoZgh>jCT)i$#l#pf7G_GEoo5$;DDqn*O~*PHwH?!$Gu#|P>qcHj%V)`{kI(knDJm>AB(`?@0Ru7Hk$HSk>4xjJiLSzl4S71X0s`*iEacQ0Abp6_{PQONV4o@=zenAl*FYDTZHTV6z^C-9C=Q`D(zjz505zJ9(2jPd!7$Y!sEo7Yjk$guKEbXpBgOTR#+)iW&Edf#Ks(?^g|Pi>qzP~$1n@)=w;9Wj%dCr-QDetRxFcYMxXDBTx+-Lt2HTX8WSrE~i2A-boyqx2fFG0ckNu;Ai$_zqY2=>An%iq==1+KV~UcrMg0_pgP2amugIMJco~Z-MUL(se&MktwtJ!@MDkQX1{v0_qR9|M=fm$B||i*eBDkSaLp|dn=@O$C0M)ZRuqNe|IbZ_ZCP`(+foLtOl@R@q@SSP4x8td`S0??fw*6_7;u7<rVzh`KdU5HQN7tf8W{!WM3kCOs~)c&v%4VkjD(}Frxxi|Jexa{H1udQK2*$)cj!>=2A=PH-&a+r}kWW7Pc7c=Wi0c5b+|2Y7*i{Ltj+wMXd-XoQr<a(9bgT&+B_YJa%5ay6j@<EAC^Qvf6$fjGyn}g=nS2aIQE~)X}Q11M~R?K^IrLSYd%YYhTDsF;0-AC#=R)m+XrB;>dzFUl;2$@oaqA=){`4ZQ-4LE3C&j(^H)5barwDN%jt#K7L)S&+{52Ut{Do$Mkw46L(vzpYIP-@kJQD2CjMWyktwbNBHOy)Y`IEVnyPJXR)KVgnD-bs?eDQ$lZ#JP8-FWDZyz*>U^}?*A>axni-y76YTTe%9RBYqFxa=`4<IKwnREXMnRp0QF%@FA|IuFb;KWYX+e~f)@yFUjC(s(c#ZNu@qHg;QEio3(E3cwyJOHH-~aTk;1k=o&i9(+3bv0R=v+^51lZ`|!zZraYRWPswc^Orhsl_E3{Xu0{K)i!W}%%G7hNuD87^7bAw3-#q|XP8#fD<#eD0kV#tR?62FQ<$Bs3{PtMdq@5Fu=eaK$lWat50wxfSjxs&g61xp2+LXj!)=^$OQ1gHz(`VtrNvSp?rj%QaY8G3AZ09wYouxtB&HS&~?l&uI16#riq_Hdh4ueT^Du;oeSVUpdrmY*O3pirZMhGFxwn_Qb(%2`08!*5nI=SiG6qo~F{7N-LFLb6g5z`!&HnTLa~q>TyMw8l#NDz7^65DlNRSR;{@{<|{P$R*0vMqiq8Xv}-Q-l!+6UJsaif$S>XycPG_~pfz}QH=97ZpQ$623gJww&oAnH?4tS=K#dM=Jy55^xs$rvWHtp>Fj4c#*_I`lRs%gd_vv{;dr4YJwIWMf`f$dCvggr-O4``vPb#~H#n_1iNc-K|hsIyto~Y+o6b35hWZP`E25SVp?yBtf%a5N5pMA{8T8%B}BxNaX7MqjSyzcbvzYMTl#Q(GH2+ws~@s<q~;njfZ59$8;x2gBW)Yd=U*7oPy#~*Iry@Nw|PTst3_n&`{sGWO0nS`D2VY+^RH;e+#2JFuV{6)oxTrx;tT5)UwLuSO;sKW)Qzu5jN$DGZI_sYAh;yKiZdHPCSt{mQoZpwU;o?x-xvjMxy0UNm2rpp>{pg?-hg{;K}b6gWhg|90v*1gl`L%u{Up6@lAE6uo+r)`FqC|ht8@MT8sQ!JJ>$gFj1?qb#Jk9nR@?^QEk$)rnd#uH>`lTIr%!%L~7KLfJ1mqUI^2~@ndn1A7cI7izv06$fX*Z{B#-8HSkiga`%UUwyb{HViEd}8_BOw$=-!?*Y=AFdxi{`99Z_}Ba&7TcO7IuRRdk3PKU>iU`Ac(?o_G4A7zaCZ=y<ss67{a(A};hEwrKakdJg)SIl{NBOVew)#fu7Cd6joU8>t*nqsWapIl?eo}A<<sWJ^!UmB9dP!LVVcERgcNcUIT4!7$!VE=A*P44QY*bUZ-Vs`Q+q^C7lqq@ly~-^^96&f4<hPK233=0$tmIX-^QLE5<6O9NH3JQU~+|K8<Z^uoj=2KLYRHRcJ`olvV4}44x#k)kj`ky|I;#FFuB&7Xv8Li%IULbhuyr-)6O1L+3CquabAgn#xE8bv1!D)7S{$TtlwnF`Ke{^45Ky~bb4wP{{D%r^4wYouJ+@=5gUdz%CV*qesI@0d&g2_1SR;0WB+&8xL2>WJLO)7h@1#UEi4h|)b@yiIq3+8h*<kIE|@6TmF*Gnv?8oSgn&@0usC6b315sIhKRyyM8@rB^d9TIzEj<(thI}U`LdVTKe)70o_ochYTl#abEkI9ib2h+F*3Z9njKQHe6zq3Vn}m|a}jcWa!(Gb=4p|L(dtbGHEPlV3gg}UklaR=&pd<GmuRkiQS9gJLFN3QOc#!u45}tI*O(Y)H8(8qW6Xq#yPEx%Xs&)yZ1wCx<r<=EX4UAGLDe)zVL#02Az?x^+<;V8T{5{YC}}nsbdBalAN(eRPEW2iB22DlTm-g>u!~nPnf{{5)mCgW=o-xpLD)?Oot<2K%J?ulq*UybxUlzSyu{{Otu`8Th2}aFt=VMI>B)uGM>#ztT&@j^N3<g^qGBe-u*sk+Cf6z}?KXqP=@Tkp<Mfaui)LZ702eQDXu&(T$)GDHm+czECWET!qgCmnpB~a<v-pK2f@HX0a>INO@yehpY_9h)s!ax+x4B-<u|E*M1q8|<Zeg)UCokf;lRNbFK_`znwN@|66`mYY3J}!Af?-_3iW~@CwA&1-RyZ{6^)`c=SylvEB&LVtvwFD*o~&N7Lp?yNZ3dm5T=vSeZks`8CpT!V!`zSx>q!c>Xtvn9gwIDE#72XL6$jT&$xQ~8Zrc2*6+;@f;DlET!PyJU0`{kj+YCB?K+m9CZ8PZP<QgrF5%WW0A=P5=SNsKL!6Cf!Zks{%imRm{{5FHmPOj44%`1@yK)G1_le}nhwew<|L8m9zM5B$~X3%-f)o#*pYnXZCgj=Fj@e)?#cw(uy8C1@%XqaBn*9M(DT9w{O=cb3`DYsqV8vyhov*6W6gQ^v$e|FX^yf)}`M>FeRJ+}G&eJg*zyS=)3ly7{VdSaxF4^dBywD#omZ~yQA1C~+%)&')).decode())
ARCHIVE = Path('Archive/20261204_final')


def exists(p):
    return os.path.lexists(p)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()


def rel(s):
    p=PurePosixPath(s)
    if p.is_absolute() or not p.parts or any(x in ('..','.') for x in p.parts):raise RuntimeError(f'Unsafe relative path: {s}')
    return Path(*p.parts)


def no_symlink_parents(p, base):
    # Protect against redirecting a destination outside its expected directory.
    if p!=base and base not in p.parents:raise RuntimeError(f'Path outside expected base: {p}')
    q=p.parent
    while q!=base:
        if q.is_symlink():raise RuntimeError(f'Symlink ancestor: {q}')
        q=q.parent


def regular(p):
    s=p.lstat()
    if not stat.S_ISREG(s.st_mode):raise RuntimeError(f'Expected regular file: {p}')
    return s


def same_file(a,b):
    return exists(a) and exists(b) and not a.is_symlink() and not b.is_symlink() and os.path.samestat(a.stat(),b.stat())


def match_inventory(p,r):
    s=regular(p)
    if (s.st_size,s.st_mtime_ns,f'{s.st_dev}:{s.st_ino}') != (r['size_bytes'],r['mtime_ns'],r['inode']):
        raise RuntimeError(f'File changed since inventory: {p}')
    if r['sha256'] and sha(p)!=r['sha256']:raise RuntimeError(f'Inventory hash mismatch: {p}')


def move_file(src,dst,expected=None):
    # Exclusive hardlink, verify contents, then unlink original. No overwrite;
    # interruption after link creation is recoverable on the next execution.
    if src==dst:raise RuntimeError('Identical source/destination')
    if not exists(src):
        if not exists(dst):raise RuntimeError(f'Both paths missing: {src}, {dst}')
        regular(dst)
        if expected and sha(dst)!=expected:raise RuntimeError(f'Archived digest mismatch: {dst}')
        return
    regular(src); dst.parent.mkdir(parents=True,exist_ok=True)
    h=sha(src)
    if expected and h!=expected:raise RuntimeError(f'Source hash mismatch: {src}')
    if exists(dst):
        if not same_file(src,dst):raise RuntimeError(f'Destination exists, refusing overwrite: {dst}')
    else:os.link(src,dst,follow_symlinks=False)
    if not same_file(src,dst) or sha(dst)!=h:raise RuntimeError(f'Verification failed; source retained: {src}')
    src.unlink()


def nearest_existing(p):
    while not exists(p):p=p.parent
    return p


def check_device(src,dst):
    if src.stat().st_dev!=nearest_existing(dst.parent).stat().st_dev:raise RuntimeError(f'Cross-filesystem move refused: {src} -> {dst}')


def pin_location(pin,root,home,scripts):
    p=rel(pin['path'])
    if pin['scope']=='project':return root/p
    if pin['scope']=='scripts':return scripts/p
    if pin['scope']=='home_evidence':
        consolidated=root/'Research_evidence'/p
        return consolidated if exists(consolidated) else home/p
    raise RuntimeError(f'Unknown pin scope: {pin["scope"]}')


def pins_check(root,home,scripts):
    for p in DATA['pins']:
        f=pin_location(p,root,home,scripts)
        if not f.is_file() or sha(f)!=p['expected_sha256']:raise RuntimeError(f'Pinned dependency missing/changed: {f}')
    print(f'Pinned dependencies: {len(DATA["pins"])}/{len(DATA["pins"])} SHA-256 matches',flush=True)


def journal_read(path):
    if not path.exists():return {}
    result={}
    for line in path.read_text().splitlines():
        r=json.loads(line)
        if r.get('action')=='archive_intent':result[r['path']]=r['sha256']
    return result


def append_journal(path,row):
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())


def csv_write(p,rows):
    if not rows:return
    # Exclusive creation: never overwrite an existing research record.
    if p.exists():return
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def plan_archive(root,journal):
    ready=[];already=[]
    for r in DATA['plan']:
        p=rel(r['path']); src=root/p; dst=root/ARCHIVE/'files'/p
        no_symlink_parents(src,root);no_symlink_parents(dst,root)
        if exists(src):
            match_inventory(src,r);check_device(src,dst)
            if exists(dst) and not same_file(src,dst):raise RuntimeError(f'Archive collision: {dst}')
            ready.append(r)
        elif exists(dst):
            regular(dst)
            if r['path'] not in journal or sha(dst)!=journal[r['path']]:raise RuntimeError(f'Unverified previous archive move: {dst}')
            already.append(r)
        else:raise RuntimeError(f'Missing inventory file: {src}')
    return ready,already


def imports_plan(root,home,old_scripts,extras):
    # Only project-specific top-level names and explicitly named extras.
    # Nothing in IsaacLab, arbitrary home directories, or unrelated downloads.
    imports=[]; planned=set()
    def add(src,dst,alias=False):
        src=src.absolute();dst=dst.absolute()
        if src==dst:return
        if src.is_symlink():
            if src.resolve()==dst and exists(dst):return
            raise RuntimeError(f'Unexpected source symlink: {src}')
        if not exists(src):return
        if src in planned:return
        if exists(dst):raise RuntimeError(f'Consolidation collision: {dst}; resolve manually')
        if root in src.parents or src==root or src in root.parents or src==home or src in home.parents:raise RuntimeError(f'Unsafe import: {src}')
        if src.name=='IsaacLab' or 'IsaacLab' in src.parts:raise RuntimeError(f'IsaacLab is excluded: {src}')
        if not src.is_file() and not src.is_dir():raise RuntimeError(f'Unsupported import: {src}')
        no_symlink_parents(dst,root);check_device(src,dst);planned.add(src);imports.append((src,dst,alias))
    new_scripts=root/'G1script'
    if old_scripts.is_symlink():
        if old_scripts.resolve()!=new_scripts:raise RuntimeError(f'Unexpected legacy script link: {old_scripts}')
    elif exists(old_scripts):add(old_scripts,new_scripts,True)
    elif not new_scripts.is_dir():raise RuntimeError('G1script is missing')
    elif not exists(old_scripts):
        # A previous run may have stopped after rename but before making the compatibility link.
        pass
    home_aero=home/'g1_physical_aero_audit.zip'; new_aero=root/'Research_evidence'/home_aero.name
    if home_aero.is_symlink():
        if home_aero.resolve()!=new_aero:raise RuntimeError('Unexpected home aerodynamic archive link')
    elif exists(home_aero):add(home_aero,new_aero,True)
    for p in sorted(root.parent.glob(root.name+'_archive*')):
        if p.is_symlink():continue
        if p.is_dir():add(p,root/'Archive'/'previous'/p.name,True)
    downloads=home/'Downloads'
    if downloads.is_dir():
        for p in sorted(downloads.iterdir()):
            if p==old_scripts or p.is_symlink():continue
            if p.is_dir():
                if re.match(r'^G1_(?:final_)?(?:cleanup_)?inventory[_-]',p.name,re.I) or re.match(r'^G1_(?:final_)?cleanup[_-](?:review|inventory)[_-]',p.name,re.I):add(p,root/'Research_evidence'/'Inventories'/p.name)
                continue
            if not p.is_file():continue
            if not re.match(r'^(?:G1[_ -]|run_g1_|audit_g1_|patch_g1_|evaluate_g1_)',p.name,re.I):continue
            if p.suffix.lower() in ('.pdf','.docx','.pptx','.md'):
                dst=root/'Research_documents'/p.name
            elif p.suffix.lower() in ('.py','.sh'):
                dst=root/'G1script'/'Imported_Downloads'/p.name
            else:dst=root/'Research_evidence'/'Imported_Downloads'/p.name
            add(p,dst)
    for p in extras:
        p=p.expanduser().absolute()
        if home not in p.parents or p in (home/'Downloads',home/'isaac',home/'Documents',home/'Desktop'):
            raise RuntimeError(f'--extra must be a specific research file or folder within home: {p}')
        if not exists(p):raise RuntimeError(f'Extra research file/folder missing: {p}')
        add(p,root/'Research_evidence'/'Additional'/p.name)
    # Check destination conflicts among all planned imports.
    dsts=[d for _,d,_ in imports]
    if len(set(dsts))!=len(dsts):raise RuntimeError('Duplicate consolidation destinations')
    return imports


def do_import(src,dst,alias,root,journal):
    no_symlink_parents(dst,root)
    dst.parent.mkdir(parents=True,exist_ok=True)
    if exists(dst):raise RuntimeError(f'Destination exists: {dst}')
    if src.is_dir():
        # Rename the intact tree, preserving every file, inode and relative path.
        if src.is_symlink():raise RuntimeError(f'Unexpected symlink: {src}')
        os.rename(src,dst)
    else:move_file(src,dst)
    if alias:src.symlink_to(dst,target_is_directory=dst.is_dir())
    append_journal(journal,{'action':'consolidated','from':str(src),'to':str(dst),'compatibility_link':alias})


def restore(root,jpath,apply,only=None):
    j=journal_read(jpath); n=0
    for r in DATA['plan']:
        if only and r['path']!=only:continue
        src=root/ARCHIVE/'files'/rel(r['path']);dst=root/rel(r['path'])
        if not exists(src):continue
        no_symlink_parents(src,root);no_symlink_parents(dst,root)
        h=j.get(r['path'])
        if not h or sha(src)!=h:raise RuntimeError(f'Archive cannot be verified: {src}')
        if exists(dst) and not same_file(src,dst):raise RuntimeError(f'Restore collision: {dst}')
        n+=1
        if apply:
            move_file(src,dst,h);append_journal(jpath,{'action':'restored','path':r['path'],'sha256':h})
    print(('Restored' if apply else 'Would restore'),n,'historical files. G1script and research documents stay consolidated.')


def make_gallery(root):
    gallery=root/'Presentation_videos'/'Core_selected'
    gallery.mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(DATA['video_index'],1):
        if r['status']!='active':continue
        f=root/rel(r['path'])
        if not f.is_file():raise RuntimeError(f'Core video missing: {f}')
        # Number plus provenance; links are relative, and do not consume video storage.
        path=Path(r['path']);stem=path.stem
        if path.name.startswith('train_'):
            stem=path.parent.parent.name+'_'+stem
        elif 'Final_SAC_' in r['path']:stem='FINAL_Step81_36mps_OU_'+stem
        elif path.name.startswith('adaptive_live'):stem=path.parent.parent.name+'_'+stem
        link=gallery/f'{i:03d}_{stem}.mp4'
        target=os.path.relpath(f,link.parent)
        if exists(link):
            if not link.is_symlink() or os.readlink(link)!=target:raise RuntimeError(f'Gallery collision: {link}')
        else:link.symlink_to(target)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    ap.add_argument('--apply',action='store_true',help='Execute verified moves. Without this, preview only.')
    ap.add_argument('--restore-archived',action='store_true',help='Restore historical data, leave consolidated layout intact')
    ap.add_argument('--restore-path',help='Restore one original project-relative file; requires --apply to modify')
    ap.add_argument('--extra',action='append',type=Path,default=[],help='Explicit additional G1-related file or directory to import')
    a=ap.parse_args();home=Path.home().resolve();root=a.root.expanduser().resolve()
    if not root.is_dir() or root in (home,home/'isaac',home/'Downloads',Path('/')) or 'IsaacLab' in root.parts:ap.error('Specific G1 project directory required')
    old=home/'Downloads'/'G1script';new=root/'G1script'
    scripts=new if new.is_dir() else old
    archive=root/ARCHIVE; journal=archive/'cleanup_journal.jsonl'
    if a.restore_archived or a.restore_path:
        restore(root,journal,a.apply,a.restore_path);return
    pins_check(root,home,scripts)
    ready,already=plan_archive(root,journal_read(journal)); imports=imports_plan(root,home,old,a.extra)
    print(f'Archive candidates: {len(ready)} files / {sum(r["size_bytes"] for r in ready)/1e9:.3f} GB')
    print(f'Already archived: {len(already)} files; all verified against journal')
    for src,dst,alias in imports:print(f'CONSOLIDATE {src} -> {dst}'+(' (legacy link)' if alias else ''))
    print('Core video links:',sum(r['status']=='active' for r in DATA['video_index']))
    print('All archive files stay inside the project. This does NOT reclaim their disk space.')
    if not a.apply:
        print('DRY RUN: no changes. Re-run with --apply after reviewing paths.');return
    archive.mkdir(parents=True,exist_ok=True)
    with (archive/'.cleanup.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Recheck plan after obtaining the lock; no other G1 jobs should be running.
        ready,already=plan_archive(root,journal_read(journal));imports=imports_plan(root,home,old,a.extra)
        csv_write(archive/'archive_plan.csv',DATA['plan']);csv_write(root/'Presentation_videos'/'core_video_index.csv',DATA['video_index'])
        for src,dst,alias in imports:do_import(src,dst,alias,root,journal)
        # Recover compatibility links if interrupted immediately after rename.
        for orig,dest in ((old,new),(home/'g1_physical_aero_audit.zip',root/'Research_evidence'/'g1_physical_aero_audit.zip')):
            if not exists(orig) and exists(dest):orig.parent.mkdir(parents=True,exist_ok=True);orig.symlink_to(dest,target_is_directory=dest.is_dir())
        pins_check(root,home,new)
        for i,r in enumerate(ready,1):
            p=rel(r['path']);src=root/p;dst=root/ARCHIVE/'files'/p
            match_inventory(src,r);h=sha(src)
            append_journal(journal,{'action':'archive_intent','path':r['path'],'sha256':h})
            move_file(src,dst,h)
            append_journal(journal,{'action':'archived','path':r['path'],'sha256':h})
            if i%25==0 or i==len(ready):print(f'Archived {i}/{len(ready)}',flush=True)
        make_gallery(root);pins_check(root,home,new)
        ready2,done=plan_archive(root,journal_read(journal));assert not ready2 and len(done)==len(DATA['plan'])
        print('SUCCESS: consolidation and archived-file verification complete.')
        print('Root:',root);print('Scripts:',new);print('Gallery:',root/'Presentation_videos'/'Core_selected');print('Archive:',archive);print('Journal:',journal)

if __name__=='__main__':
    try:main()
    except (RuntimeError,OSError,ValueError) as e:
        print('STOP:',e,file=sys.stderr);sys.exit(1)
