"""Freeze a balanced 160-case exploratory probe suite before prediction."""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE/'artifacts/robustness'

# Authored meaning-preserving paraphrases. No predictions used for selection.
PARA=[
('花呗账单可以提前还清吗','能不能在还款日前结清花呗账单'),
('怎么查询借呗还有多少额度','在哪里能看到借呗剩余可借金额'),
('银行卡预留手机号如何更换','怎样修改银行卡绑定的手机号码'),
('花呗还款日在哪里查看','怎么知道花呗是哪一天需要还款'),
('转账成功后对方多久能收到钱','转账完成到对方到账要多长时间'),
('信用卡丢失后该怎么挂失','信用卡找不到了如何办理挂失'),
('花呗分期以后能提前结清吗','已经分期的花呗账单是否允许提前还清'),
('借呗提前还款会收手续费吗','提前结清借呗需不需要额外手续费'),
('怎样查询花呗的历史还款记录','花呗以前还过的钱在哪里查看记录'),
('支付宝登录密码忘了怎么办','忘记支付宝登录口令后怎么找回'),
('怎么取消花呗的自动还款功能','花呗自动扣款应该在哪里关闭'),
('银行卡转账失败的钱会退回来吗','银行卡转账没有成功会不会返还款项'),
('借呗逾期以后怎样恢复使用','借呗因逾期不能用了如何重新使用'),
('支付宝实名认证如何办理','怎样完成支付宝的真实身份认证'),
('为什么余额宝的钱转不出来','余额宝无法转出资金是什么原因'),
('花呗退款后账单会怎么变化','商家退款会怎样影响花呗待还账单'),
('如何下载支付宝交易明细','支付宝的交易记录怎样导出'),
('花呗分期每一期要还多少','花呗账单分期后的单期还款金额怎么查'),
('银行卡支付的每日限额怎么修改','如何调整银行卡一天可以支付的最高金额'),
('花呗可以用来购买火车票吗','买火车票的时候能不能选择花呗付款'),
]
OPPOSITE=[
('如何开通花呗自动还款','如何关闭花呗自动还款'),
('怎样绑定一张银行卡','怎样解绑银行卡'),
('怎么开启支付宝刷脸支付','怎么关闭支付宝刷脸支付'),
('如何允许花呗用于本次付款','如何禁止花呗用于本次付款'),
('怎样打开交易到账提醒','怎样关闭交易到账提醒'),
('如何申请解冻我的银行卡','如何申请冻结我的银行卡'),
('怎样启用支付宝免密支付','怎样停用支付宝免密支付'),
('花呗逾期了会产生费用吗','花呗没有逾期会产生逾期费用吗'),
('花呗额度用完后还能付款吗','花呗额度没用完时能付款吗'),
('借呗已经还清为什么仍有欠款','借呗还没有还清为什么仍有欠款'),
('怎么把钱转入余额宝','怎么把钱从余额宝转出'),
('如何提高银行卡每日支付限额','如何降低银行卡每日支付限额'),
('怎样订阅花呗账单通知','怎样取消订阅花呗账单通知'),
('如何设置允许陌生人转账给我','如何设置不允许陌生人转账给我'),
('怎么把这张卡设为默认付款卡','怎么取消这张卡的默认付款设置'),
('花呗已经退款为何还有待还款','花呗还没有退款为何还有待还款'),
('怎样打开支付宝付款码','怎样关闭支付宝付款码'),
('如何授权商家自动扣款','如何撤销商家自动扣款授权'),
('如何开通花呗服务','如何关闭花呗服务'),
('怎样启用银行卡境外支付','怎样停用银行卡境外支付'),
]
INTENT=[
('怎么申请提高花呗额度','怎么查询花呗目前额度'),
('借呗到账要多长时间','借呗借款利息是多少'),
('怎么修改支付宝登录密码','怎么修改支付宝支付密码'),
('花呗分期操作步骤是什么','花呗分期需要满足什么条件'),
('银行卡转账一天限额多少','银行卡转账单笔手续费多少'),
('如何查询借呗还款日期','如何修改借呗还款日期'),
('花呗退款什么时候到账','花呗退款以后还要不要还款'),
('怎么查询信用卡账单','怎么申请信用卡账单分期'),
('花呗逾期有什么影响','花呗逾期费用怎么计算'),
('支付宝实名认证需要什么材料','支付宝实名认证如何解除'),
('余额宝转出手续费是多少','余额宝转出到账时间是多久'),
('怎么查询银行卡余额','怎么查询银行卡开户行'),
('借呗为什么不能借款','借呗为什么不能提前还款'),
('怎么导出支付宝交易记录','怎么删除支付宝交易记录'),
('银行卡挂失需要多久','银行卡挂失需要多少钱'),
('花呗收款码如何申请','花呗收款金额如何提现'),
('花呗能不能买火车票','花呗买火车票能不能退票'),
('信用卡如何设置自动还款','信用卡如何查询自动还款记录'),
('花呗最低还款额是多少','花呗最低还款利息是多少'),
('支付宝转账给错人如何追回','支付宝转账给错人如何投诉'),
]
TYPO=[
('我想查一下花呗还款日期','我想查一下花呗还欵日期'),
('借呗借的钱多久到账','借呗借的钱多久到帐'),
('花呗为什么无法使用','花呗为什麽无法使用'),
('银行卡预留手机号怎么更换','银行卡预留手机昊怎么更换'),
('花呗账单在哪里查看','花呗帐单在哪里查看'),
('借呗还清了怎么还显示欠款','借呗还清了怎么还显式欠款'),
('支付宝怎么修改支付密码','支付宝怎么修该支付密码'),
('花呗能不能提前还款','花呗能不可以提前还款'),
('借呗为什么不能借钱','借呗为啥不能借钱'),
('余额宝转出多久到账','余额宝转出多久到帐'),
('银行卡转账失败怎么办','银行卡转帐失败怎么办'),
('花呗分期怎么操作','花呗分期咋操作'),
('支付宝登录密码忘记了','支付宝登錄密码忘记了'),
('花呗已经还清为什么不能用','花呗已经还清为啥不能用'),
('如何取消银行卡绑定','如何取销银行卡绑定'),
('信用卡的还款日怎么查询','信用卡的还欵日怎么查询'),
('花呗退款记录在哪里','花呗退欵记录在哪里'),
('借呗额度怎么提升','借呗额渡怎么提升'),
('支付宝实名认证怎么做','支付宝实名认正怎么做'),
('怎么关闭花呗自动扣款','怎么关毕花呗自动扣款'),
]
ALIASES=[
('花呗','蚂蚁花呗','的还款日在哪里看'),('借呗','蚂蚁借呗','提前还款有手续费吗'),
('支付宝花呗','花呗','账单怎么查询'),('支付宝借呗','借呗','为什么无法借款'),
('银行卡预留手机号码','银行卡预留手机号','怎样修改'),('支付宝登录口令','支付宝登录密码','忘了怎么找回'),
('花呗剩余可用额度','花呗剩余额度','在哪里查看'),('银行卡开户银行','银行卡开户行','怎么查询'),
('花呗自动扣款功能','花呗自动还款功能','如何关闭'),('支付宝交易明细','支付宝交易记录','如何导出'),
]
ENTITY_NEG=[
('花呗逾期费用如何计算','借呗逾期费用如何计算'),('花呗还款日是哪天','借呗还款日是哪天'),
('余额宝收益怎么计算','余利宝收益怎么计算'),('花呗和借呗有何区别','花呗和网商贷有何区别'),
('支付宝登录密码怎么找回','银行卡取款密码怎么找回'),('花呗退款记录在哪里查','银行卡退款记录在哪里查'),
('信用卡账单分期利息多少','花呗账单分期利息多少'),('支付宝账户如何注销','银行卡账户如何注销'),
('借呗的借款利息是多少','网商贷的借款利息是多少'),('余额宝转出何时到账','银行卡转账何时到账'),
]
NUM_POS=[
('花呗分3期每期要还多少钱','花呗分三期每期要还多少钱'),
('借呗借100元一天利息多少','借呗借一百元一天利息多少'),
('花呗欠200元怎么还清','花呗欠两百元怎么还清'),
('花呗每月10号还款能改吗','花呗每月十号还款能改吗'),
('信用卡分12期利息是多少','信用卡分十二期利息是多少'),
('转账500元需要多少手续费','转账五百元需要多少手续费'),
('借呗借款30天利息怎么计算','借呗借款三十天利息怎么计算'),
('花呗逾期2天会有什么影响','花呗逾期两天会有什么影响'),
('银行卡每日限额1000元怎么调整','银行卡每日限额一千元怎么调整'),
('花呗账单分6期能提前结清吗','花呗账单分六期能提前结清吗'),
]
NUM_NEG=[
('花呗分3期每期要还多少钱','花呗分6期每期要还多少钱'),
('借呗借100元一天利息多少','借呗借1000元一天利息多少'),
('花呗欠200元最低还款多少','花呗欠2000元最低还款多少'),
('花呗逾期1天罚息多少','花呗逾期30天罚息多少'),
('信用卡分6期总利息多少','信用卡分12期总利息多少'),
('转账500元需要多少手续费','转账50000元需要多少手续费'),
('借呗借款7天利息怎么计算','借呗借款90天利息怎么计算'),
('花呗账单100元分期每月还多少','花呗账单1000元分期每月还多少'),
('银行卡每日限额1000元能转2000元吗','银行卡每日限额10000元能转2000元吗'),
('借呗欠款1000元逾期10天利息多少','借呗欠款1000元逾期100天利息多少'),
]


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    cases=[]
    def add(category,a,b,label,rationale,base_a=None,base_b=None,base_label=1,relation='label_preserving'):
        cases.append({'id':f'probe_{len(cases)+1:03d}','category':category,'sentence1':a,'sentence2':b,
                      'label':label,'base_sentence1':base_a or a,'base_sentence2':base_b or a,
                      'base_label':base_label,'relation':relation,'rationale':rationale,
                      'label_status':'AI-authored provisional; no independent human double annotation'})
    for a,b in PARA:add('同义改写',a,b,1,'请求的操作或事实一致，表达不同。')
    for a,b in OPPOSITE:add('否定与相反操作',a,b,0,'操作方向或关键事实条件相反。',relation='label_changing')
    for a,b in INTENT:add('同主题不同意图',a,b,0,'涉及同一主题，但所求信息或操作不同。',relation='label_changing')
    for a,b,suffix in ALIASES:add('实体与别名',a+suffix,b+suffix,1,'本例使用同一实体/字段的别名。')
    for a,b in ENTITY_NEG:add('实体与别名',a,b,0,'本集采用目标及关键条件一致的规则；这里目标不同，需要分别回答。',relation='label_changing')
    for a,b in NUM_POS:add('数字与条件',a,b,1,'阿拉伯数字与中文数字等值，关键条件未变。')
    for a,b in NUM_NEG:add('数字与条件',a,b,0,'关键金额、期限或期数不同，所问数量答案或判断可能不同。',relation='label_changing')
    for a,b in TYPO:add('非标准表达与字形',a,b,1,'按本例预期语义理解，轻微错字、字形或口语变化保留原意。')
    for label,pairs in [(1,PARA[:10]),(0,OPPOSITE[:10])]:
        for a,b in pairs:
            add('礼貌词与标点','您好，请问：'+a+'？谢谢！','想咨询一下，'+b+'？',label,
                '添加礼貌前后缀与标点，不改变原问题关系。',a,b,label)
    for label,pairs in [(1,PARA[10:]),(0,OPPOSITE[10:])]:
        for a,b in pairs:
            a='请帮我解答：'+a;b='请帮我解答：'+b
            add('问题顺序交换',b,a,label,'相同问题对交换次序，语义匹配标签应保持。',a,b,label)
    assert len(cases)==160
    assert Counter(c['label'] for c in cases)=={0:80,1:80}
    assert set(Counter(c['category'] for c in cases).values())=={20}
    pairs=[tuple(sorted((c['sentence1'],c['sentence2']))) for c in cases]
    assert len(set(pairs))==160,'Duplicate probe question pairs'
    payload=''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases)
    target=ROOT/'challenge_v1.jsonl'
    if target.exists() and target.read_text(encoding='utf-8')!=payload:
        raise FileExistsError('Frozen suite already exists with different content; create a new version')
    target.write_text(payload,encoding='utf-8')
    review=ROOT/'challenge_review.csv'
    if not review.exists():
        with review.open('w',encoding='utf-8-sig',newline='') as stream:
            rows=[{**c,'reviewer_1_label':'','reviewer_2_label':'','adjudicated_label':'','review_notes':''} for c in cases]
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    manifest=ROOT/'challenge_manifest.json'
    if not manifest.exists():
        manifest.write_text(json.dumps({'version':1,'frozen_utc':datetime.now(timezone.utc).isoformat(),
            'sha256':digest,'n_cases':160,'label_counts':dict(Counter(c['label'] for c in cases)),
            'categories':dict(Counter(c['category'] for c in cases)),
            'label_policy':'Match requires same requested operation/fact, target, and essential conditions. Numeric spelling and aliases may preserve meaning. Target/amount changes are case-specific, not automatically negative.',
            'limitations':['AI-authored labels, not independently double-annotated','Template-related and correlated cases; not a representative random sample',
                'Label policy may be stricter than AFQMC for entity/condition changes','Exploratory diagnostic set, never used for tuning'],
            'frozen_before_prediction':True},ensure_ascii=False,indent=2),encoding='utf-8')
    else:assert json.loads(manifest.read_text(encoding='utf-8'))['sha256']==digest
    print('FROZEN:',len(cases),'cases; SHA256',digest,flush=True)


if __name__=='__main__':main()
