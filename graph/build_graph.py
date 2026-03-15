import networkx as nx

def build_crime_graph(df):

    G = nx.Graph()

    for _, row in df.iterrows():

        location = row['location']
        crime = row['crime_type']
        hour = row['hour']

        G.add_node(location, type='location')
        G.add_node(crime, type='crime')
        G.add_node(hour, type='time')

        G.add_edge(location, crime)
        G.add_edge(location, hour)
        G.add_edge(crime, hour)

    return G


def get_graph_hotspots(G):

    centrality = nx.degree_centrality(G)

    sorted_nodes = sorted(
        centrality.items(),
        key=lambda x: x[1],
        reverse=True
    )

    hotspots = []

    for node, score in sorted_nodes[:10]:

        hotspots.append({
            "node": node,
            "score": round(score,4)
        })

    return hotspots