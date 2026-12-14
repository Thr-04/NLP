"""Local-only TF-IDF / BERT comparison demo. No additional web packages."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

import joblib
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer

BASE=Path(__file__).resolve().parent


class Models:
    def __init__(self):
        torch.set_num_threads(4)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.lock=threading.Lock()
        self.tfidf=joblib.load(BASE/'artifacts/tfidf/model.joblib')
        folder=BASE/'artifacts/bert/best_model'
        self.config=json.loads((folder/'decision_threshold.json').read_text(encoding='utf-8'))
        self.tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        self.bert=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,use_safetensors=True).to(self.device).eval()

    def predict(self,left,right):
        with self.lock:
            started=time.perf_counter()
            vec=self.tfidf['vectorizer'].transform([left,right])
            score=max(0.0,min(1.0,float(vec[0].multiply(vec[1]).sum())))
            tf={'score':score,'label':int(score>=self.tfidf['threshold']),
                'threshold':float(self.tfidf['threshold']),'latency_ms':round((time.perf_counter()-started)*1000,2)}
            if self.device=='cuda': torch.cuda.synchronize()
            started=time.perf_counter()
            full=self.tokenizer(left,right,truncation=False)
            truncated=len(full['input_ids'])>self.config['max_length']
            inputs=self.tokenizer(left,right,truncation=True,max_length=self.config['max_length'],
                                  padding=True,pad_to_multiple_of=8,return_tensors='pt').to(self.device)
            with torch.inference_mode():
                if self.device=='cuda':
                    with torch.autocast('cuda',dtype=torch.float16): logits=self.bert(**inputs).logits
                else: logits=self.bert(**inputs).logits
                score=float(logits.double().softmax(-1)[0,1].cpu())
            bert={'score':score,'label':int(score>=self.config['threshold']),
                  'threshold':self.config['threshold'],'latency_ms':round((time.perf_counter()-started)*1000,2)}
        return {'tfidf':tf,'bert':bert,'agree':tf['label']==bert['label'],'truncated':truncated,'device':self.device}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8501)
    args=parser.parse_args()
    models=Models()
    class Handler(BaseHTTPRequestHandler):
        def respond(self,status,payload,content_type='application/json; charset=utf-8'):
            body=json.dumps(payload,ensure_ascii=False).encode('utf-8') if isinstance(payload,dict) else payload
            self.send_response(status);self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.end_headers();self.wfile.write(body)

        def do_GET(self):
            if self.path=='/':
                self.respond(200,(BASE/'demo.html').read_bytes(),'text/html; charset=utf-8')
            elif self.path=='/api/health': self.respond(200,{'status':'ready','device':models.device})
            else: self.respond(404,{'error':'未找到页面'})

        def do_POST(self):
            if self.path!='/api/predict':
                self.respond(404,{'error':'未找到接口'});return
            if self.headers.get('Origin') not in (None,f'http://127.0.0.1:{args.port}',f'http://localhost:{args.port}'):
                self.respond(403,{'error':'仅接受本机页面请求'});return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=20000:
                    self.respond(413,{'error':'请求过大或为空'});return
                payload=json.loads(self.rfile.read(length))
                if not isinstance(payload,dict): raise ValueError('请求必须是 JSON 对象')
                a,b=payload.get('sentence1'),payload.get('sentence2')
                if not isinstance(a,str) or not isinstance(b,str) or not a.strip() or not b.strip():
                    raise ValueError('请填写两个问题')
                if max(len(a),len(b))>2000: raise ValueError('每个问题最多 2000 字')
            except (ValueError,TypeError,UnicodeDecodeError) as error:
                self.respond(400,{'error':str(error)});return
            try: self.respond(200,models.predict(a.strip(),b.strip()))
            except Exception:
                import traceback;traceback.print_exc()
                self.respond(500,{'error':'预测失败，请检查本地服务日志'})
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'READY http://127.0.0.1:{args.port} device={models.device}',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__=='__main__':main()
