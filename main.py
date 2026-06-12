import socket
import time
import threading
import queue

from sentence_transformers import SentenceTransformer, util
from transformers import MistralForCausalLM, AutoTokenizer, pipeline
import os
import cv2
import numpy as np

import json
import base64
import websockets
import asyncio


def impresion(dato:dict) ->None:
    global action

    print("\033[H\033[J")

    for i in range(3):
        if i == 0:
            print("-"*60)
            print("|", " "*3, 'IDs', " "*3, "|", "CPUs", " "*5, "|"," "*3 , "MEMORY", " "*5, "|", "ACTION", " "*3, "|", end="")
            print()
            print("-"*60)
    
    for clave, valor in dato.items():
        if isinstance(valor, list):
            print("|", " "*4, clave, " "*3, "|", " "*4, valor[1][0], "%", " "*3, "|", " "*4, valor[1][1], "%", "|", " "*4, "---" if action == [] else("".join(action[1:]) if action[0] == clave else "--"), " "*3, "|", end="")        
            print()
            print("-"*60)



class process:

    def __init__(self, ruta=None):
        
        if ruta is not None:
            self.model_sentence = SentenceTransformer(f"{ruta}/models/sentence-transformers")
            try:
                    
                self.model_mistal = MistralForCausalLM.from_pretrained(
                    f"{ruta}/models/mistral",
                    device_map="auto",
                    low_cpu_mem_usage=True
                )
                self.tokenizer = AutoTokenizer.from_pretrained(f"{ruta}/models/mistral")
                self.generador = pipeline(
                    'text-generation',
                    model = self.model_mistal,
                    tokenizer = self.tokenizer
                )
            except:
                self.model_mistal = None
        else:
            self.model_sentence = None
            self.model_mistal = None


    def opencv(self, x:bytes, filtro:str) ->bytes:
        if not isinstance(x, bytes):
            raise TypeError(f'La funcion opencv espera como argumento "bytes" y les has pasado {type(x)}')
        elif not isinstance(filtro, str):
            raise TypeError(f'El filtro como segundo parametro debe ser un texto "str" pero le has pasado {type(filtro)}:\nejemplo: P.opencv(x, "gray"); las opciones esperadas son: gray, rgb, hsv')
        frame = np.frombuffer(x, dtype=np.uint8)
        frame = cv2.imdecode(frame, cv2.IMREAD_COLOR)
        cv2.imshow('f', frame)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()
        print("color establecido")

        if filtro == "gray":
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif filtro == "rgb":
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        elif filtro == "hsv":
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        
        _, frame = cv2.imencode('.jpg', frame)
        frame = base64.b64encode(frame).decode('utf-8')

        return frame

    

    def llm(self, x:list)->bytes:
        
        if not isinstance(x, list):
            raise TypeError(f'Error en el tipo de datos, x debe ser "str" pero le has pasado "{type(x)}"')
        elif self.model_sentence is None:
            raise Exception('El modelo llm no se cargó correctamente')

        message = [
            {'role':'user', 'content':x[0]}
        ]
        prompt = self.tokenizer.apply_chat_template(message, tokenize=False, chat_template=x[1], add_generation_prompt=True)
        resultados = self.generador(
            prompt,
            temperature=0.3,
            max_new_tokens=50,
            top_p=0.9
        )
        return resultados[0]['generated_text'].encode()


    def sentence(self, x:dict)->bytes:

        if not isinstance(x, dict):
            raise TypeError('x debe ser un "dict" y le has pasado {}'.format(type(x)))
        elif self.model_sentence is None:
            raise Exception('El modelo de simillitud no se cargó correctamente')


        pregunta_encode = self.model_sentence.encode(x['pregunta'], convert_to_tensor=True)
        respuestas_encode = self.model_sentence.encode(x['respuestas'], convert_to_tensor=True)        

        respuesta = util.cos_sim(pregunta_encode, respuestas_encode)
        respuesta = torch.argmax(respuesta, dim=1).item()
        respuesta = x['respuestas'][respuesta].encode()

        return respuesta



class sock:

    num = [i for i in range(1, 10)]

    def __init__(self, host='0.0.0.0', port=12345, server=True):
        
        self.busy = set()
        self.cola = queue.Queue()
        self.host = host
        self.port = port
        self.server = server
        self.response_server = None
        if not self.server:
            self.datos_recv_socket = b""
            self.proceso_client = None

            try:
                import psutil
                global psutil
                print('psutil importado')
            except BaseException as e:
                print(e)
                exit()
        self.s = None
        self.clientes = []
        self.borrar = False
        self.msg = None
        self.computers = {}
        self.id = None

        self.configuration()
        threading.Thread(target=self.start, daemon=True).start()
        if self.server:
            threading.Thread(target=lambda:asyncio.run(self.main()), daemon=True).start()

        self.loop()



    def configuration(self):

        self.s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if self.server:
            self.s.bind((self.host, self.port))
            self.s.listen(1)
            print("escuchando en todas las interfaces")
        else:
            self.s.connect((self.host, self.port))
            print("conectado con", self.s)
            self.id = self.s.recv(10).decode()
            print("mi id", self.id)
    
    def start(self):

        if self.server:
            n = [c for c in sock.num if c not in self.computers.keys()][0]
            if not n:
                return
            conn, addr = self.s.accept()
            print("nueva maquina conectada")

            conn.send(str(n).encode())
            self.computers[n] = conn
            self.clientes.append(conn)
            self.start()
        else:
            pass


    async def handler(self, ws):

        t1, t2 = asyncio.create_task(client_recv(ws)), asyncio.create_task(client_send(ws))

        await asyncio.gather(
            t1, t2
        )

    async def client_send(self, ws):

        while ws.state.value == 1:
            if self.response_server:
                await ws.send(self.response_server)
                print("respuesta enviada")
                await ws.close()
            await asyncio.sleep(1)

    async def client_recv(self, ws):
        d = b""
        while ws.state.value == 1:
            try:
                data = await ws.recv()
                if data:
                    if "FIN" in data:
                        
                        data = [proceso, d, filtro]
                        self.cola.put(data)
                    else:
                        proceso = data.split("º")[0]
                        filtro = data.split("º")[2]
                        d += data.split("º")[1].encode()
                    
                    await asyncio.sleep(0.003)


            except Exception as e:
                break

    

    async def main(self):
        async with websockets.serve(self.handler, '0.0.0.0', 33214) as ws:
            print("Escuchando conexion websockets en todas las interfaces ...")
            await asyncio.Future()

    def loop(self):

        if self.server:
            try:
                while True:

                    if not self.cola.empty():
                        threading.Thread(target=self.envio_datos, daemon=True).start()
                        
                    if len(self.clientes) > 0:
                        for c in self.clientes:
                            try:
                                headers = json.dumps({'status':'ok'})
                                c.send(headers.encode())
                                time.sleep(1)

                                res = c.recv(1024).decode()
                            except:
                                self.borrar = c
                                raise Exception('borrar')

                            res = [float(c) for c in res.split(",")]

                            self.computers[int(res[0])] = [c, res[1:]]
                            impresion(self.computers)                    
                        if self.msg is not None:
                            conn = self.computers[disponible[0]][0]
                            conn.send(b'datos para procesar')
                            time.sleep(1)
                            response = conn.recv((1024 ** 2)*10).decode()

            except KeyboardInterrupt:
                self.s.close()
                print("cerrado por el usuario")

            except BaseException as e:

                if str(e) == "borrar":
                    self.clientes.pop(self.clientes.index(self.borrar))
                    try:
                        for clave, valor in self.computers.items():
                            if isinstance(valor, list):
                                for r in valor:
                                    if r == self.borrar:
                                        print("key encontrado")
                                        key = clave
                            else:
                                if valor == self.borrar:
                                    print("key encontrado sin lista")
                                    key = clave

                        self.computers.pop(key)
                        self.borrar = False
                        print(self.computers)

                    except BaseException as h:
                        print(h)
                print("Error: ", e)
                self.loop()


        else:
            d = b""
            try:
                while True:
                    res = self.s.recv((1024 ** 2)*10)
                    d += res
                    try:
                        datos = json.loads(d.decode())
                    except:
                        print("incompleto")
                        continue
                    

                    if "status" in datos:
                        print(datos)
                        data = self.status()
                        self.s.send(f"{data}".encode())
                        d = b""
                        continue

                    else:


                        print("archivo recibido completo")
                        self.proceso_client = datos['proceso']
                        filtro = datos.get('filtro', None)
                        self.datos_recv_socket = datos['data']


                        if self.proceso_client == "opencv":
                            self.datos_recv_socket = base64.b64decode(self.datos_recv_socket)

                            print("proccesando")
                            response = P.opencv(self.datos_recv_socket, filtro)
                            print("fin del proceso")
                            response = json.dumps({'response':response})
                            self.s.send(response.encode())
                            print("respuesta devuelta")

                        elif self.proceso_client == "llm":

                            response = self.datos_recv_socket
                            response = response.split("|")
                            response = P.llm(response)
                            response = json.dumps({'response':response})    
                            self.s.send(response.encode())


                        elif self.proceso_client == "sentence":
                            response = self.datos_recv_socket
                            pregunta = response.split("|")[0]
                            respuestas = response.split("|")[1:]

                            response = P.sentence({'pregunta':pregunta, 'respuestas':respuestas})
                            response = json.dumps({'response':response})
                            self.s.send(response.encode())

                        d = b""


            except KeyboardInterrupt:
                self.s.close()
                print("cerrado por el usuario")

            except BaseException as e:
                print("Error: ", e)
                self.loop()


    def envio_datos(self):
        global action


        datos = self.cola.get()
        proceso, dato, filtro = datos

        if proceso == "opencv":
            ids_relevantes_al_proceso = []

            for clave, valor in self.computers.items():
                if clave in [1, 2, 4, 5, 6, 8]:
                    ids_relevantes_al_proceso.append((clave, valor))
            
            maquina_disponible = min(ids_relevantes_al_proceso, key=lambda x: x[1][1])
            id_dismponible = maquina_disponible[0]
            sock = maquina_disponible[1][0]

        elif proceso == "llm":
            ids_relevantes_al_proceso = []

            for clave, valor in self.computers.items():
                if clave not in [3]:
                    continue

                ids_relevantes_al_proceso.append((clave, valor))

            maquina_disponible = min(ids_relevantes_al_proceso, key=lambda x: x[1][1])
            id_dismponible = maquina_disponible[0]
            sock = maquina_disponible[1][0]

        elif proceso == "sentence":
            ids_relevantes_al_proceso = []

            for clave, valor in self.computers.items():
                if clave in [3, 9, 7]:
                    continue
                ids_relevantes_al_proceso.append((clave, valor))
            
            maquina_disponible = min(ids_relevantes_al_proceso, key=lambda x: x[1][1])
            id_dismponible = maquina_disponible[0]
            sock = maquina_disponible[1][0]



        headers = f"""
        --headers--
        proceso={proceso}
        filtro={filtro}
        --headers--
        """
        try:
            sock.send(headers.encode())
            time.sleep(1)
            chuck = 1024 * 300
            tamaño = len(dato)
            enviado = 0
            g = 0

            for i in range(0, len(dato), chuck):
                print(i)
                d = dato[i:i+chuck]
                enviado += len(d)
                sock.send(d)
                g = int(i * 10 /tamaño)

                action = [id_dismponible, f"[", ">"*g, "]", f"{i*100/tamaño:.0f} %"]

            action = []

            sock.send(b"FIN")
            self.response_server = sock.recv((1024**2)*5)

        except BaseException as e:
            print("Error de envio a la maquina", e)

        self.cola.task_done()  

    def status(self):

        cpu = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory().percent

        return f"{self.id}, {cpu}, {memory}"


action = []
P = process(ruta = os.path.abspath(os.path.join("..")))
objeto = sock(host="192.168.0.182", server=False)


