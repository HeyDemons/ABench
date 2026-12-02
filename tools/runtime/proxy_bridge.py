"""Task-local proxy bridge for an occupied rootless Docker daemon.

Host: python proxy_bridge.py unix /run/user/$UID/abench-proxy.sock
Namespace: nsenter -U --preserve-credentials -n -t <rootlesskit-child-pid> python proxy_bridge.py tcp /run/user/$UID/abench-proxy.sock

Run tcp mode only inside the rootless network namespace: port 17891 binds all
interfaces there so build --network host and bridge sidecars can share it.
Host unix mode forwards solely to the existing loopback proxy on port 7890.
Stop both task-owned processes when no builds/sidecars need the forwarded proxy.
"""
import socket,threading,select,sys,os
mode,path=sys.argv[1:]
def copy(client):
 upstream=socket.socket(socket.AF_UNIX if mode=='tcp' else socket.AF_INET,socket.SOCK_STREAM)
 try:
  upstream.connect(path if mode=='tcp' else ('127.0.0.1',7890))
  while True:
   read,_,_=select.select([client,upstream],[],[],120)
   if not read:return
   for src in read:
    data=src.recv(65536)
    if not data:return
    (upstream if src is client else client).sendall(data)
 finally:client.close();upstream.close()
s=socket.socket(socket.AF_INET if mode=='tcp' else socket.AF_UNIX,socket.SOCK_STREAM)
if mode=='tcp':s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
s.bind(('0.0.0.0',17891) if mode=='tcp' else path)
if mode=='unix':os.chmod(path,0o600)
s.listen()
while True:
 c,_=s.accept();threading.Thread(target=copy,args=(c,),daemon=True).start()
