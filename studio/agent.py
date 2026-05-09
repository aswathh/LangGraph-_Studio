import os
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq

from langgraph.graph import START,StateGraph,END,MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv

load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

def add(a: int,b: int) -> int:
  """add a and b.

  Args:
      a:first int
      b:second int
  """
  return a + b

def multiply(a: int,b: int) -> int:
  """Multiply a and b.

  Args:
      a:first int
      b:second int
  """
  return a * b

def divide(a: int,b: int) -> int:
  """divide a and b.

  Args:
      a:first int
      b:second int
  """
  return a / b

tools =[add, multiply, divide]

llm = ChatGroq(model="llama-3.1-8b-instant",
                temperature=0
               )

llm_tools = llm.bind_tools(tools)

#system messages 

sys_msg = SystemMessage(content="You are a helpful assistant tasked with writing performing arithmetic on a set of inputs")

#Node
def assistant(state: MessagesState):
  return {"messages":[llm_tools.invoke([sys_msg]+ state["messages"])]}

#Build Graph

builder = StateGraph(MessagesState)
builder.add_node("assistant",assistant)
builder.add_node("tools",ToolNode(tools))
builder.add_edge(START,"assistant")
builder.add_conditional_edges(
  "assistant",tools_condition
)
builder.add_edge("tools", "assistant")

# Compile graph 

graph = builder.compile()