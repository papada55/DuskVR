#include <limits.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
int main(int argc, char**argv) {
    char root[PATH_MAX];
    ssize_t n=readlink("/proc/self/exe",root,sizeof(root)-1);
    if(n<1 || (size_t)n>=sizeof(root)-1) {perror("DuskVR path");return 1;}
    root[n]=0;
    char *p=strrchr(root,'/');
    if (!p) return 1;
    *p=0;
    if(chdir(root)!=0) {perror("DuskVR");return 1;}
    const char* clean[]={"PYTHONHOME","PYTHONPATH","LD_LIBRARY_PATH","LD_PRELOAD","VIRTUAL_ENV","CONDA_PREFIX","TORCH_EXTENSIONS_DIR","TRANSFORMERS_CACHE","HF_MODULES_CACHE",NULL};
    for(int i=0;clean[i];i++)unsetenv(clean[i]);
    char *python="./runtime/bin/python3.10";
    char **args=calloc(argc+14,sizeof(char*));
    if(!args)return 1;
    int i=0;
    args[i++]=python;args[i++]="-I";args[i++]="-S";args[i++]="-B";args[i++]="-u";args[i++]="-X";args[i++]="utf8";args[i++]="-c";
    args[i++]="import os,runpy,sys;sys.path.insert(0,os.path.abspath('app'));runpy.run_path(os.path.abspath('app/installer.py'),run_name='__main__')";
#ifdef PICO
    args[i++]="--usb";
#endif
    for(int a=1;a<argc;a++)args[i++]=argv[a];
    execv(python,args);
    perror("DuskVR Python");
    return 1;
}
