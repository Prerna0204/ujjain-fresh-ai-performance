import json
import urllib.error
import urllib.request
import streamlit as st
import pandas as pd
from analyzer import read_jmeter, summarize, transaction_summary, evaluate, make_prompt

st.set_page_config(page_title='AI + JMeter | Ujjain Fresh', page_icon='🥬', layout='wide')
st.title('🥬 Ujjain Fresh | AI + JMeter Analyzer')
st.caption('Local JMeter CSV analysis + optional Ollama Llama 3.2 analysis. Nothing is uploaded to a cloud service by this app.')
with st.sidebar:
    st.header('Configuration')
    p95_limit = st.number_input('P95 threshold (ms)', min_value=1, max_value=600000, value=1000)
    error_limit = st.number_input('Max error rate (%)', min_value=0.0, max_value=100.0, value=1.0, step=0.1)
    model = st.text_input('Ollama model', value='llama3.2:3b')
    endpoint = st.text_input('Local Ollama endpoint', value='http://127.0.0.1:11434/api/generate')
    st.caption('Use only a trusted local Ollama endpoint. Model must already be downloaded.')
file = st.file_uploader('Upload JMeter CSV-formatted .jtl or .csv', type=['csv','jtl'])
if file is None:
    st.info('Upload your results.csv to see metrics, charts, SLA checks and AI analysis.')
    st.stop()
try:
    df=read_jmeter(file.getvalue())
    metrics=summarize(df)
    transactions=transaction_summary(df)
except Exception as exc:
    st.error(f'Unable to read JMeter data: {exc}')
    st.stop()

st.subheader('Performance overview')
cols=st.columns(5)
for col, (label,value) in zip(cols,[('Requests',f"{metrics['samples']:,}"),('Average',f"{metrics['avg_ms']} ms"),('P95',f"{metrics['p95_ms']} ms"),('P99',f"{metrics['p99_ms']} ms"),('Errors',f"{metrics['error_pct']}%")]):
    col.metric(label,value)
c1,c2,c3=st.columns(3)
c1.metric('Throughput',f"{metrics['throughput_rps']} req/s")
c2.metric('Recorded sample span',f"{metrics['sample_span_sec']} s")
c3.metric('Peak active threads',str(metrics['peak_threads']) if metrics['peak_threads'] is not None else 'Not recorded')
checks=evaluate(metrics,p95_limit,error_limit)
st.subheader('SLA checks')
st.write(f"P95 ≤ {p95_limit} ms: **{'PASS ✅' if checks['p95'] else 'FAIL ❌'}**")
st.write(f"Errors ≤ {error_limit}%: **{'PASS ✅' if checks['error_rate'] else 'FAIL ❌'}**")
st.caption('These are configurable learning thresholds, not contractual SLAs. Throughput is estimated from first sample start to last sample completion.')
st.subheader('Response time over time')
plot=df.sort_values('datetime')[['datetime','elapsed']].set_index('datetime')
st.line_chart(plot, y='elapsed', y_label='Response time (ms)')
st.subheader('Transactions')
st.dataframe(transactions, use_container_width=True, hide_index=True)
with st.expander('Response codes and raw sample preview'):
    st.json(metrics['response_codes'])
    st.dataframe(df.drop(columns=['passed','datetime']).head(25),use_container_width=True)

st.subheader('🤖 Ollama performance analysis')
st.warning('AI conclusions are hypotheses, not proven bottlenecks. Never submit customer PII, secrets or sensitive URLs to an untrusted model.')
if st.button('Analyze with local Ollama',type='primary'):
    if not endpoint.startswith(('http://127.0.0.1:', 'http://localhost:')):
        st.error('For safety, configure a localhost Ollama endpoint.')
    else:
        prompt=make_prompt(metrics,transactions,{'p95_ms':p95_limit,'error_pct':error_limit})
        body=json.dumps({'model':model,'prompt':prompt,'stream':False,'options':{'temperature':0.2}}).encode('utf-8')
        request=urllib.request.Request(endpoint,data=body,headers={'Content-Type':'application/json'},method='POST')
        with st.spinner('Waiting for local Ollama model...'):
            try:
                with urllib.request.urlopen(request,timeout=180) as response:
                    answer=json.load(response).get('response','')
                if not answer:
                    raise ValueError('Ollama returned no text')
                st.session_state['ai_answer']=answer
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                st.error(f'Ollama request failed: {exc}. Check that Ollama is running and the model appears in `ollama list`.')
if st.session_state.get('ai_answer'):
    st.markdown(st.session_state['ai_answer'])
    st.download_button('Download AI analysis (.txt)',st.session_state['ai_answer'],file_name='ujjain_fresh_ai_analysis.txt',mime='text/plain')
report={'metrics':metrics,'thresholds':{'p95_ms':p95_limit,'error_pct':error_limit},'sla_checks':checks,'transactions':transactions.to_dict(orient='records')}
st.download_button('Download metrics report (.json)',json.dumps(report,indent=2),file_name='ujjain_fresh_metrics.json',mime='application/json')
