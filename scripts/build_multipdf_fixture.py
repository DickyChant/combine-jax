"""A two-channel v11 card with discrete alternatives and channel-mask controls."""

from pathlib import Path
import subprocess

import numpy as np

from combine_jax.root_io import load_root


def build_multipdf_fixture(directory):
    root=load_root();directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    workspace=root.RooWorkspace("w")
    slope=root.RooRealVar("multi_slope","",-.02,-.06,.02);slope.setError(.005)
    c0=root.RooConstVar("multi_c0","",1.)
    c1=root.RooRealVar("multi_c1","",1.2,.2,3.);c1.setError(.1)
    c2=root.RooRealVar("multi_c2","",.8,.2,3.);c2.setError(.1)
    rng=np.random.default_rng(7710)
    for channel in ("choice","control"):
        x=root.RooRealVar("mass_"+channel,"",125.,100.,180.);x.setBins(20)
        mean=root.RooConstVar("signal_mean_"+channel,"",125.)
        sigma=root.RooConstVar("signal_sigma_"+channel,"",4.)
        signal=root.RooGaussian("signal_"+channel,"",x,mean,sigma)
        if channel=="choice":
            category=root.RooCategory("pdf_index","PDF choice")
            expo=root.RooExponential("alternative_exp","",x,slope)
            bern=root.RooBernstein("alternative_bern","",x,root.RooArgList(c0,c1,c2))
            background=root.RooMultiPdf("background_choice","",category,root.RooArgList(expo,bern))
            background.setCorrectionFactor(.7)
        else:
            background=root.RooUniform("background_control","",root.RooArgSet(x))
        norm=root.RooArgSet(x)
        data=root.RooDataHist("data_"+channel,"",root.RooArgList(x))
        for coordinate in np.arange(102.,180.,4.):
            x.setVal(float(coordinate))
            expected=4*(8*signal.getVal(norm)+60*background.getVal(norm))
            data.add(norm,float(rng.poisson(expected)))
        getattr(workspace,"import")(signal,root.RooFit.RecycleConflictNodes())
        getattr(workspace,"import")(background,root.RooFit.RecycleConflictNodes())
        getattr(workspace,"import")(data)
    workspace.writeToFile(str(directory/"shapes.root"))
    card=directory/"card.txt"
    card.write_text("""imax 2
jmax 1
kmax *
------------
shapes * * shapes.root w:$PROCESS_$CHANNEL
shapes data_obs * shapes.root w:data_$CHANNEL
------------
bin choice control
observation -1 -1
------------
bin choice choice control control
process signal background signal background
process 0 1 0 1
rate 8 60 8 60
------------
lumi lnN 1.025 - 1.025 -
background_norm lnN - 1.10 - 1.10
pdf_index discrete
multi_slope flatParam
multi_c1 flatParam
multi_c2 flatParam
""")
    path=directory/"workspace.root"
    result=subprocess.run(["text2workspace.py",str(card),"--channel-masks","-o",str(path)],cwd=directory,text=True,capture_output=True)
    (directory/"text2workspace.log").write_text(result.stdout+result.stderr);result.check_returncode()
    return path


def build_shared_multipdf_fixture(directory):
    """Two channels whose RooMultiPdfs share one shape parameter (native maskChannels=2 profiling)."""
    root=load_root();directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    workspace=root.RooWorkspace("w")
    shared=root.RooRealVar("shared_slope","",-.02,-.06,.02);shared.setError(.005)
    rng=np.random.default_rng(7711)
    for channel,start in (("a",-.035),("b",-.005)):
        x=root.RooRealVar("mass_"+channel,"",125.,100.,180.);x.setBins(20)
        mean=root.RooConstVar("signal_mean_"+channel,"",125.)
        sigma=root.RooConstVar("signal_sigma_"+channel,"",4.)
        signal=root.RooGaussian("signal_"+channel,"",x,mean,sigma)
        private=root.RooRealVar("slope_"+channel,"",start,-.06,.02);private.setError(.005)
        expos=[root.RooExponential("shared_exp_"+channel,"",x,shared),
               root.RooExponential("private_exp_"+channel,"",x,private)]
        category=root.RooCategory("index_"+channel,"PDF choice")
        background=root.RooMultiPdf("background_"+channel,"",category,root.RooArgList(*expos))
        background.setCorrectionFactor(.5)
        norm=root.RooArgSet(x)
        data=root.RooDataHist("data_"+channel,"",root.RooArgList(x))
        for coordinate in np.arange(102.,180.,4.):
            x.setVal(float(coordinate))
            data.add(norm,float(rng.poisson(4*(6*signal.getVal(norm)+50*background.getVal(norm)))))
        getattr(workspace,"import")(signal,root.RooFit.RecycleConflictNodes())
        getattr(workspace,"import")(background,root.RooFit.RecycleConflictNodes())
        getattr(workspace,"import")(data)
    workspace.writeToFile(str(directory/"shapes.root"))
    card=directory/"card.txt"
    card.write_text("""imax 2
jmax 1
kmax *
------------
shapes * * shapes.root w:$PROCESS_$CHANNEL
shapes data_obs * shapes.root w:data_$CHANNEL
------------
bin a b
observation -1 -1
------------
bin a a b b
process signal background signal background
process 0 1 0 1
rate 6 50 6 50
------------
lumi lnN 1.025 - 1.025 -
background_norm lnN - 1.10 - 1.10
index_a discrete
index_b discrete
shared_slope flatParam
slope_a flatParam
slope_b flatParam
""")
    path=directory/"workspace.root"
    result=subprocess.run(["text2workspace.py",str(card),"-o",str(path)],cwd=directory,text=True,capture_output=True)
    (directory/"text2workspace.log").write_text(result.stdout+result.stderr);result.check_returncode()
    return path



def build_independent_multipdf_fixture(directory):
    """Four channels with independent RooMultiPdfs: one each in a, b, c (3, 2 and 3 alternatives)
    and two in d, whose candidate fits share a channel."""
    root=load_root();directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    workspace=root.RooWorkspace("w")
    rng=np.random.default_rng(7712)
    keep=[]
    def alternatives(x,name,count,start):
        slope=root.RooRealVar("slope_"+name,"",start,-.08,-.001);slope.setError(.005)
        power=root.RooRealVar("power_"+name,"",-3.,-9.,-.5);power.setError(.2)
        c1=root.RooRealVar("c1_"+name,"",.9,.05,3.);c1.setError(.1)
        c2=root.RooRealVar("c2_"+name,"",.6,.05,3.);c2.setError(.1)
        c0=root.RooConstVar("c0_"+name,"",1.)
        keep.extend([slope,power,c0,c1,c2])
        made=[root.RooExponential("exp_"+name,"",x,slope),
              root.RooGenericPdf("pow_"+name,"","TMath::Power(@0/100.,@1)",root.RooArgList(x,power)),
              root.RooBernstein("bern_"+name,"",x,root.RooArgList(c0,c1,c2))][:count]
        keep.extend(made)
        category=root.RooCategory("index_"+name,"PDF choice");keep.append(category)
        pdf=root.RooMultiPdf("background_"+name,"",category,root.RooArgList(*made))
        pdf.setCorrectionFactor(.5)
        return pdf
    layout={"a":[("a",3,-.030)],"b":[("b",2,-.015)],"c":[("c",3,-.045)],"d":[("d1",2,-.020),("d2",3,-.010)]}
    for channel,members in layout.items():
        x=root.RooRealVar("mass_"+channel,"",125.,100.,180.);x.setBins(20)
        mean=root.RooConstVar("mean_"+channel,"",125.);sigma=root.RooConstVar("sigma_"+channel,"",4.)
        keep.extend([x,mean,sigma])
        signal=root.RooGaussian("signal_"+channel,"",x,mean,sigma)
        backgrounds=[alternatives(x,name,count,start) for name,count,start in members]
        norm=root.RooArgSet(x)
        data=root.RooDataHist("data_"+channel,"",root.RooArgList(x))
        for coordinate in np.arange(102.,180.,4.):
            x.setVal(float(coordinate))
            expected=4*(6*signal.getVal(norm)+sum(50*b.getVal(norm) for b in backgrounds))
            data.add(norm,float(rng.poisson(expected)))
        for pdf in (signal,*backgrounds):
            getattr(workspace,"import")(pdf,root.RooFit.RecycleConflictNodes())
        getattr(workspace,"import")(data)
    workspace.writeToFile(str(directory/"shapes.root"))
    names=[n for m in layout.values() for n,_,_ in m]
    processes=[(c,"signal",0) for c in layout]+[(c,"background_"+n,names.index(n)+1) for c,m in layout.items()
                                               for n,_,_ in m]
    processes.sort(key=lambda p:list(layout).index(p[0]))
    card=directory/"card.txt"
    card.write_text("imax 4\njmax *\nkmax *\n------------\n"
        "shapes signal * shapes.root w:signal_$CHANNEL\n"
        +"".join(f"shapes {p} {c} shapes.root w:{p}\n" for c,p,_ in processes if p!="signal")
        +"shapes data_obs * shapes.root w:data_$CHANNEL\n------------\n"
        "bin "+" ".join(layout)+"\nobservation "+" ".join("-1" for _ in layout)+"\n------------\n"
        "bin "+" ".join(c for c,_,_ in processes)+"\n"
        "process "+" ".join(p for _,p,_ in processes)+"\n"
        "process "+" ".join(str(i) for _,_,i in processes)+"\n"
        "rate "+" ".join("6" if p=="signal" else "50" for _,p,_ in processes)+"\n------------\n"
        "lumi lnN "+" ".join("1.025" if p=="signal" else "-" for _,p,_ in processes)+"\n"
        +"".join(f"index_{n} discrete\n" for m in layout.values() for n,_,_ in m)
        +"".join(f"{v}_{n} flatParam\n" for m in layout.values() for n,count,_ in m
                 for v in ("slope","power","c1","c2")[:{2:2,3:4}[count]]))
    path=directory/"workspace.root"
    result=subprocess.run(["text2workspace.py",str(card),"--channel-masks","-o",str(path)],cwd=directory,text=True,capture_output=True)
    (directory/"text2workspace.log").write_text(result.stdout+result.stderr);result.check_returncode()
    return path


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["shared"]:print(build_shared_multipdf_fixture("build/shared_multipdf_fixture"))
    elif sys.argv[1:]==["independent"]:print(build_independent_multipdf_fixture("build/independent_multipdf_fixture"))
    else:print(build_multipdf_fixture("build/multipdf_fixture"))
