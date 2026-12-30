import gradio as gr
def greet(name, intensity, random_number):
    out_number = random_number * 2
    return [f"Hello, {name}! "* int(intensity), out_number] 
demo = gr.Interface(
    fn=greet,
    inputs=["text", "slider", "number"], # Gradio components. Each input component corresponds to one of the function's parameters in order.
    outputs=["text", "number"], # Gradio components to use for the output. Eacht output component corresponds to one of the function's return values in order.
)
demo.launch(server_name="127.0.0.1", server_port=7860)

# The fn argument can be any Python function, including those that use machine learning models. Gradio automatically generates a user interface for the function, allowing users to interact with it through a web browser.
# Many Gradio components are designed for machine learning applications. 
