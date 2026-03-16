import streamlit as st
import helper_function as hp
import textwrap 

st.title("Youtube assistant")

with st.sidebar:
    with st.form(key = 'my_form'):
        youtube_url = st.sidebar.text_area("what is the youtube video URL")
        query = st.sidebar.text_area("ask me about the video ", key = "query")
        submit_button = st.form_submit_button(label = "submit")
if query and youtube_url:
    db = hp.create_vector_db_from_youtube_url(youtube_url)
    response, docs = hp.get_response_from_query(db, query)
    st.subheader("answer:")
    st.text(textwrap.fill(response, width = 80))
